#pragma once
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>

namespace short_select {
constexpr int K = 2048;
constexpr unsigned Full = 0xffffffffu;

struct Scratch {
  int hist[256], totals[8], rank, digit, size, written, pending;
  unsigned boundary[256];
  int selected[K];
};

__device__ __forceinline__ unsigned ordered(int bits) {
  unsigned u = unsigned(bits);
  if (!(u << 1)) u = 0;
  return (u >> 31) ? ~u : (u ^ 0x80000000u);
}

// Inclusive suffix gives one owner for the rank. Leave the bins clear
// for the next digit when the first bucket is too broad.
__device__ __forceinline__ void boundary(Scratch& s, int need) {
  int t = threadIdx.x, lane = t % 32;
  __syncthreads();
  int n = s.hist[t], suffix = n;
  s.hist[t] = 0;
  #pragma unroll
  for (int offset = 1; offset < 32; offset *= 2) {
    int other = __shfl_down_sync(Full, suffix, offset);
    if (lane + offset < 32) suffix += other;
  }
  if (!lane) s.totals[t / 32] = suffix;
  __syncthreads();
  #pragma unroll
  for (int i = 1; i < 8; ++i) if (i > t / 32) suffix += s.totals[i];
  if (suffix >= need && suffix - n < need) {
    s.digit = t;
    s.size = n;
    s.rank = need - (suffix - n);
  }
  __syncthreads();
}

__device__ __forceinline__ int reserve(int* cursor, bool emit) {
  unsigned bits = __ballot_sync(Full, emit);
  int lane = threadIdx.x % 32;
  int base = 0;
  if (!lane && bits) base = atomicAdd(cursor, __popc(bits));
  return __shfl_sync(Full, base, 0) + __popc(bits & ((1u << lane) - 1u));
}

__device__ __forceinline__ uint64_t full_key(int score, unsigned id) {
  return (uint64_t(ordered(score)) << 16) | (65535u - id);
}

// All records have native FP32 scores >= the seed cutoff. Refine the
// selected high half with the low half and the physical ID for ties.
__global__ void select(const int* scores, int pitch, const uint16_t* ids, int stride,
                       const int* counts, const float* tau, int* error,
                       const int* pool_status, int* out, const int64_t* order) {
  __shared__ Scratch s;
  int row = blockIdx.x, t = threadIdx.x;
  int n = counts[row];
  if (*pool_status || error[row] || n < K || n > stride || n > pitch) {
    if (!t) atomicOr(error + row, 1);
    return;
  }
  scores += int64_t(row) * pitch;
  ids += int64_t(row) * stride;
  out += (order ? order[row] : int64_t(row)) * K;
  if (n == K) {
    #pragma unroll
    for (int i = t; i < K; i += 256) out[i] = ids[i];
    return;
  }
  s.hist[t] = 0;
  if (t == 0) s.written = s.pending = 0;
  unsigned base = ordered(__float_as_int(tau[row])) >> 16;
  __syncthreads();
  #pragma unroll 4
  for (int i = t; i < n; i += 256) {
    unsigned hi = ordered(scores[i]) >> 16;
    atomicAdd(s.hist + min(hi - base, 255u), 1);
  }
  boundary(s, K);
  if (s.digit == 255) {
    // First select the exponent/sign prefix, then the high eight mantissa bits.
    for (int i = t; i < n; i += 256) atomicAdd(s.hist + (ordered(scores[i]) >> 24), 1);
    boundary(s, K);
    const unsigned page = s.digit;
    const int within = s.rank;
    for (int i = t; i < n; i += 256) {
      const unsigned key = ordered(scores[i]);
      if ((key >> 24) == page) atomicAdd(s.hist + ((key >> 16) & 255u), 1);
    }
    boundary(s, within);
    base = page << 8;
  }
  unsigned top = s.digit + base;
  if (s.size <= 256) {
    #pragma unroll 2
    for (int b = 0; b < n; b += 256) {
      int i = b + t;
      unsigned key = i < n ? ordered(scores[i]) : 0;
      unsigned id = i < n ? ids[i] : 0;
      bool win = (key >> 16) > top;
      int p = reserve(&s.written, win);
      if (win) s.selected[p] = id;
      if (i < n && (key >> 16) == top)
        s.boundary[atomicAdd(&s.pending, 1)] = (key << 16) | (65535u - id);
    }
    __syncthreads();
    if (t < s.size) {
      unsigned x = s.boundary[t];
      int rank = 0;
      #pragma unroll 4
      for (int i = 0; i < s.size; ++i) rank += s.boundary[i] > x;
      if (rank < s.rank) s.selected[s.written + rank] = 65535u - (x & 65535u);
    }
  } else {
    // Saturation and large buckets use all 48 bits of the same ordering.
    uint64_t prefix = 0, mask = 0;
    int rank = K;
    for (int shift = 40; shift >= 0; shift -= 8) {
      for (int i = t; i < n; i += 256) {
        uint64_t key = full_key(scores[i], ids[i]);
        if ((key & mask) == prefix) atomicAdd(s.hist + ((key >> shift) & 255), 1);
      }
      boundary(s, rank);
      prefix |= uint64_t(s.digit) << shift;
      mask |= uint64_t(255) << shift;
      rank = s.rank;
    }
    // Match the Record5 boundary capacity even on an all-equal row.
    // Widening the records must not suppress an existing recovery.
    unsigned in_bucket = 0;
    for (int i = t; i < n; i += 256) {
      uint64_t key = full_key(scores[i], ids[i]);
      in_bucket += (key >> 28) == (prefix >> 28);
      if (key >= prefix) s.selected[atomicAdd(&s.written, 1)] = ids[i];
    }
    in_bucket = __reduce_add_sync(Full, in_bucket);
    if (!(t & 31)) atomicAdd(&s.pending, int(in_bucket));
    __syncthreads();
    if (s.pending > 4096) {
      if (!t) atomicOr(error + row, 1);
      return;
    }
  }
  __syncthreads();
  #pragma unroll
  for (int i = t; i < K; i += 256) out[i] = s.selected[i];
}

inline void launch_impl(torch::Tensor scores, torch::Tensor ids, torch::Tensor counts, torch::Tensor tau,
                   torch::Tensor error, torch::Tensor status, torch::Tensor out, const int64_t* order=nullptr) {
  int rows = scores.size(0);
  c10::cuda::CUDAGuard guard(scores.device());
  select<<<rows,256,0,at::cuda::getCurrentCUDAStream()>>>(
      scores.data_ptr<int>(), scores.stride(0), reinterpret_cast<const uint16_t*>(ids.data_ptr<uint8_t>()),
      ids.stride(0) / 2, counts.data_ptr<int>(), tau.data_ptr<float>(), error.data_ptr<int>(),
      status.data_ptr<int>(), out.data_ptr<int>(), order);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
inline void launch(torch::Tensor scores, torch::Tensor ids, torch::Tensor counts, torch::Tensor tau,
                   torch::Tensor error, torch::Tensor status, torch::Tensor out) {
  launch_impl(scores, ids, counts, tau, error, status, out);
}
inline void scatter(torch::Tensor scores, torch::Tensor ids, torch::Tensor counts, torch::Tensor tau,
                    torch::Tensor error, torch::Tensor status, torch::Tensor out, torch::Tensor order) {
  launch_impl(scores, ids, counts, tau, error, status, out, order.data_ptr<int64_t>());
}
}  // namespace short_select
