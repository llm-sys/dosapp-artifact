#pragma once
// Query ordering runs during operand refresh. Only the fixed, ordered
// tensors and their permutation are consumed by the captured graph.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace dosa_prologue {

// Eight lanes own one 128-byte key. Each page has 64 consecutive keys
// followed by their 64 FP32 scales. Only the live prefix is permuted.
struct PagedKeys {
  const uint8_t* pages;
  const int32_t* table;
  const int64_t* perm;
  uint8_t* keys;
  float* scales;
  int64_t* forward;
  int64_t* inverse;
  int capacity;
};

__device__ __forceinline__ void pack_paged_key(PagedKeys kv, int row, int live) {
  const auto& [pages, table, perm, keys, scales, forward, inverse, capacity] = kv;
  const int lane = threadIdx.x & 7;
  if (row >= capacity) return;
  const int ix = row < live ? int(perm[row]) : row;
  const bool valid = unsigned(ix) < unsigned(live);
  const int64_t pg = valid ? table[ix / 64] : 0;
  const int offset = ix & 63;
  const uint8_t* page = pages + pg * 8448;
  const uint8_t* src = page + offset * 128;
  uint8_t* dst = keys + int64_t(row) * 128;
  if ((reinterpret_cast<uintptr_t>(src) & 15u) == 0) {
    reinterpret_cast<uint4*>(dst)[lane] =
        valid ? reinterpret_cast<const uint4*>(src)[lane] : make_uint4(0, 0, 0, 0);
  } else {
    // A contiguous uint8 page view can start at an arbitrary byte.
    #pragma unroll
    for (int i = lane; i < 128; i += 8) dst[i] = valid ? src[i] : 0;
  }
  if (lane == 0) {
    unsigned bits = 0;
    if (valid) memcpy(&bits, page + 8192 + offset * 4, sizeof(bits));
    scales[row] = __uint_as_float(bits);
    forward[row] = ix;
    if (valid || row >= live) inverse[ix] = row;
  }
}

// Padded destinations receive the last active row, but retain distinct
// row IDs in the stable permutation so padding never overwrites real output.
template <int H, bool Paged>
__global__ void query_tags_kernel(
    const float* __restrict__ input_w, int32_t* __restrict__ tags, int32_t* __restrict__ group_counts,
    int32_t* __restrict__ live, int n, int rows, int active, int groups, PagedKeys kv) {
  const int blk = blockIdx.x, t = threadIdx.x, row = blk * 128 + t;
  // Tagging and the key gather have no shared inputs produced by this grid.
  // Enqueue both before the order pass. Each CTA takes exactly one branch.
  if constexpr (Paged) {
    if (blk >= groups) {
      pack_paged_key(kv, (blk - groups) * 16 + t / 8, n);
      return;
    }
  }
  if (row == 0) *live = n;
  int tag = -1;
  if (row < rows) {
    const float* w_row = input_w + int64_t(min(row, active - 1)) * H;
    int pos = 0;
    #pragma unroll
    for (int h = 0; h < H; ++h) pos += (w_row[h] > 0.f) ? 1 : 0;
    tag = (pos * 16 > H * 7 ? 1 : 0) + (pos * 2 > H ? 1 : 0) + (pos * 8 > H * 5 ? 1 : 0);
    tags[row] = tag;
  }
  __shared__ int s_cnt[4];
  if (t < 4) s_cnt[t] = 0;
  __syncthreads();
  #pragma unroll
  for (int k = 0; k < 4; ++k) {
    uint32_t m = __ballot_sync(0xffffffffu, tag == k);
    if ((t & 31) == 0 && m) atomicAdd(&s_cnt[k], __popc(m));
  }
  __syncthreads();
  if (t < 4) group_counts[blk * 4 + t] = s_cnt[t];
}

// Parallel 128-thread int4 reduction over group_counts (replaces serial loop by 4 threads).
__global__ void compute_order_v2_kernel(
    const int32_t* __restrict__ tags, const int32_t* __restrict__ group_counts,
    int64_t* __restrict__ order, int rows, int num_groups) {
  const int blk = blockIdx.x, t = threadIdx.x, row = blk * 128 + t, lane = t & 31, warp = t >> 5;
  __shared__ int s_tot[4][4], s_pre[4][4], s_base[4], s_warp_cnt[4][4];
  int tot[4] = {0, 0, 0, 0}, pre[4] = {0, 0, 0, 0};
  const int4* gc4 = reinterpret_cast<const int4*>(group_counts);
  for (int g = t; g < num_groups; g += 128) {
    int4 v = gc4[g];
    tot[0] += v.x; tot[1] += v.y; tot[2] += v.z; tot[3] += v.w;
    if (g < blk) { pre[0] += v.x; pre[1] += v.y; pre[2] += v.z; pre[3] += v.w; }
  }
  #pragma unroll
  for (int k = 0; k < 4; ++k) {
    int tk = __reduce_add_sync(0xffffffffu, tot[k]);
    int pk = __reduce_add_sync(0xffffffffu, pre[k]);
    if (lane == 0) { s_tot[warp][k] = tk; s_pre[warp][k] = pk; }
  }
  __syncthreads();
  if (t < 4) {
    int gtot[4] = {0, 0, 0, 0}, gpre = 0;
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
      gtot[0] += s_tot[w][0]; gtot[1] += s_tot[w][1]; gtot[2] += s_tot[w][2]; gtot[3] += s_tot[w][3];
      gpre += s_pre[w][t];
    }
    int before = 0;
    for (int k = 0; k < t; ++k) before += gtot[k];
    s_base[t] = before + gpre;
  }
  const int tag = (row < rows) ? tags[row] : -1;
  #pragma unroll
  for (int k = 0; k < 4; ++k) {
    uint32_t m = __ballot_sync(0xffffffffu, tag == k);
    if (lane == 0) s_warp_cnt[k][warp] = __popc(m);
  }
  __syncthreads();
  #pragma unroll
  for (int k = 0; k < 4; ++k) {
    bool match = (tag == k);
    uint32_t m = __ballot_sync(0xffffffffu, match);
    if (match) {
      int dst = s_base[k];
      for (int w = 0; w < warp; ++w) dst += s_warp_cnt[k][w];
      dst += __popc(m & ((1u << lane) - 1u));
      order[dst] = int64_t(row);
    }
  }
}

template <int H>
__global__ void gather_ordered_inputs_v2_kernel(
    const int64_t* __restrict__ order, const uint8_t* __restrict__ in_q, const float* __restrict__ in_w,
    const int32_t* __restrict__ in_ends, int active, uint8_t* __restrict__ out_q, float* __restrict__ out_w,
    int32_t* __restrict__ out_starts, int32_t* __restrict__ out_ends) {
  const int dst = blockIdx.x, t = threadIdx.x;
  const int64_t src = min(int(order[dst]), active - 1);
  const uint8_t* sq = in_q + src * H * 128;
  uint8_t* dq = out_q + int64_t(dst) * H * 128;
  if ((reinterpret_cast<uintptr_t>(sq) & 15u) == 0) {
    #pragma unroll
    for (int i = t; i < H * 8; i += 256)
      reinterpret_cast<uint4*>(dq)[i] = reinterpret_cast<const uint4*>(sq)[i];
  } else {
    // A contiguous input can be a byte-offset slice.
    for (int i = t; i < H * 128; i += 256) dq[i] = sq[i];
  }
  if (t < H) out_w[int64_t(dst) * H + t] = in_w[src * H + t];
  if (t == 0) { out_starts[dst] = 0; out_ends[dst] = in_ends[src]; }
}

template <bool Paged>
inline void refresh_inputs(
    torch::Tensor input_q, torch::Tensor input_w, torch::Tensor input_ends,
    torch::Tensor q, torch::Tensor w, torch::Tensor starts, torch::Tensor ends,
    torch::Tensor order, torch::Tensor tags, torch::Tensor group_counts, torch::Tensor live, int64_t n, PagedKeys kv) {
  c10::cuda::CUDAGuard guard(input_q.device());
  const int active = input_w.size(0), rows = w.size(0), heads = w.size(1), groups = (rows + 127) / 128;
  auto stream = at::cuda::getCurrentCUDAStream();
  TORCH_CHECK((heads == 32 || heads == 64) && active > 0 && active <= rows, "invalid query shape");
  auto launch = [&]<int H>() {
    const int blocks = groups + (Paged ? (kv.capacity + 15) / 16 : 0);
    query_tags_kernel<H, Paged><<<blocks, 128, 0, stream>>>(
        input_w.data_ptr<float>(), tags.data_ptr<int32_t>(), group_counts.data_ptr<int32_t>(),
        live.data_ptr<int32_t>(), int(n), rows, active, groups, kv);
    compute_order_v2_kernel<<<groups, 128, 0, stream>>>(
        tags.data_ptr<int32_t>(), group_counts.data_ptr<int32_t>(), order.data_ptr<int64_t>(), rows, groups);
    gather_ordered_inputs_v2_kernel<H><<<rows, 256, 0, stream>>>(
        order.data_ptr<int64_t>(), input_q.data_ptr<uint8_t>(), input_w.data_ptr<float>(),
        input_ends.data_ptr<int32_t>(), active, q.data_ptr<uint8_t>(), w.data_ptr<float>(),
        starts.data_ptr<int32_t>(), ends.data_ptr<int32_t>());
  };
  if (heads == 32) launch.template operator()<32>();
  else launch.template operator()<64>();
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

inline void launch_refresh_ordered(
    torch::Tensor input_q, torch::Tensor input_w, torch::Tensor input_ends,
    torch::Tensor q, torch::Tensor w, torch::Tensor starts, torch::Tensor ends,
    torch::Tensor order, torch::Tensor tags, torch::Tensor group_counts, torch::Tensor live, int64_t n) {
  refresh_inputs<false>(input_q, input_w, input_ends, q, w, starts, ends,
                        order, tags, group_counts, live, n, {});
}

inline void launch_refresh_paged(
    torch::Tensor input_q, torch::Tensor input_w, torch::Tensor input_ends,
    torch::Tensor q, torch::Tensor w, torch::Tensor starts, torch::Tensor ends,
    torch::Tensor order, torch::Tensor tags, torch::Tensor group_counts, torch::Tensor live,
    torch::Tensor pages, torch::Tensor table, torch::Tensor perm,
    torch::Tensor keys, torch::Tensor scales, torch::Tensor forward, torch::Tensor inverse) {
  const int n = perm.numel(), capacity = keys.size(0);
  TORCH_CHECK(pages.device() == input_q.device() && table.device() == input_q.device() &&
              perm.device() == input_q.device() && pages.is_contiguous() &&
              table.is_contiguous() && perm.is_contiguous() && pages.dim() == 2 &&
              pages.size(1) == 8448 && table.numel() >= (n + 63) / 64 &&
              n > 0 && n <= capacity, "Expected contiguous 64-key pages and HOT metadata");
  PagedKeys kv{pages.data_ptr<uint8_t>(), table.data_ptr<int32_t>(), perm.data_ptr<int64_t>(),
               static_cast<uint8_t*>(keys.data_ptr()), scales.data_ptr<float>(),
               forward.data_ptr<int64_t>(), inverse.data_ptr<int64_t>(), capacity};
  refresh_inputs<true>(input_q, input_w, input_ends, q, w, starts, ends,
                       order, tags, group_counts, live, n, kv);
}

// ---------------------------------------------------------------------------
// inv_and_key_health (kernel verbatim from agy_rank_pack_sm100.cuh,
// launcher verbatim from agy_short_sm100.cu)
// ---------------------------------------------------------------------------

// Fuses inverse.scatter_(0, permutation, arange(nk)) + fields.key_health
__global__ __launch_bounds__(128, 8) void inv_and_key_health_sm100_kernel(
    const int64_t* __restrict__ perm, int64_t* __restrict__ inv,
    const uint32_t* __restrict__ k_u32, const float* __restrict__ scale,
    const int32_t* __restrict__ live_nk, int32_t* __restrict__ gain_i32, int capacity, int64_t* __restrict__ lookup
) {
    __shared__ float s_max[4];
    __shared__ int s_bad;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int idx = blockIdx.x * 128 + t;
    if (idx < capacity) {
        int64_t p = perm[idx];
        if (uint64_t(p) < uint64_t(capacity)) inv[p] = int64_t(idx);
    }
    const int nk = live_nk[0];
    const int safe_nk = min(max(nk, 0), capacity);
    bool valid = idx < safe_nk;
    bool bad_code = false, bad_scale = false;
    float my_max = 0.0f;
    if (valid) {
        const uint4* kp = reinterpret_cast<const uint4*>(k_u32 + int64_t(idx) * 32);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            uint4 v = __ldg(kp + i);
            uint32_t ws[4] = {v.x, v.y, v.z, v.w};
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint32_t y = (ws[j] & 0x7F7F7F7Fu) ^ 0x7F7F7F7Fu;
                bad_code |= (((y - 0x01010101u) & ~y & 0x80808080u) != 0u);
            }
        }
        float sc = scale[idx], ab = fabsf(sc);
        const int64_t logical = perm[idx];
        if (uint64_t(logical) < uint64_t(safe_nk))
            lookup[logical] = int64_t((uint64_t(__float_as_uint(sc)) << 32) | uint32_t(idx));
        bool fin = ab < INFINITY;
        bad_scale = (!fin) || (ab > 1.0141204197362925e31f);
        if (fin) my_max = ab;
    }
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) my_max = fmaxf(my_max, __shfl_xor_sync(0xffffffffu, my_max, d));
    if (t == 0) s_bad = ((nk < 12288 || nk > capacity) && blockIdx.x == 0) ? 1 : 0;
    __syncthreads();
    if (lane == 0) s_max[warp] = my_max;
    if (bad_code || bad_scale) atomicOr(&s_bad, 1);
    __syncthreads();
    if (t == 0) {
        float bmax = fmaxf(fmaxf(s_max[0], s_max[1]), fmaxf(s_max[2], s_max[3]));
        atomicMax(gain_i32, __float_as_int(bmax));
        if (s_bad) atomicOr(gain_i32 + 1, 1);
    }
}

inline void launch_inv_and_key_health(
    torch::Tensor perm, torch::Tensor inv, torch::Tensor k_u8, torch::Tensor scale,
    torch::Tensor live_nk, torch::Tensor gain, int64_t cap, torch::Tensor lookup) {
  c10::cuda::CUDAGuard guard(perm.device());
  int blocks = int((cap + 127) / 128);
  inv_and_key_health_sm100_kernel<<<blocks, 128, 0, at::cuda::getCurrentCUDAStream()>>>(
      perm.data_ptr<int64_t>(), inv.data_ptr<int64_t>(),
      reinterpret_cast<const uint32_t*>(k_u8.data_ptr()), scale.data_ptr<float>(),
      live_nk.data_ptr<int32_t>(), reinterpret_cast<int32_t*>(gain.data_ptr()), int(cap), lookup.data_ptr<int64_t>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// ---------------------------------------------------------------------------
// merge_seed_error (verbatim from agy_short_sm100.cu)
// ---------------------------------------------------------------------------

// Deterministic join of side-stream seed_err and filter ext_err into main-stream error
__global__ void merge_seed_error_kernel(
    int32_t* __restrict__ error,
    const int32_t* __restrict__ seed_err,
    const int32_t* __restrict__ ext_err,
    int32_t* __restrict__ counts,
    int rows) {
  const int r = blockIdx.x * 256 + threadIdx.x;
  const int ee = (ext_err[0] != 0) ? 256 : 0;
  if (r < rows) {
    const int se = seed_err[r] | ee;
    const int e = error[r] | se;
    if (se) error[r] = e;
    if (e != 0) counts[r] = 0;
  }
}

inline void launch_merge_seed_error(torch::Tensor error, torch::Tensor seed_err, torch::Tensor ext_err, torch::Tensor counts) {
  c10::cuda::CUDAGuard guard(error.device());
  const int rows = error.numel();
  merge_seed_error_kernel<<<(rows + 255) / 256, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      error.data_ptr<int32_t>(), seed_err.data_ptr<int32_t>(), ext_err.data_ptr<int32_t>(), counts.data_ptr<int32_t>(), rows);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace dosa_prologue
