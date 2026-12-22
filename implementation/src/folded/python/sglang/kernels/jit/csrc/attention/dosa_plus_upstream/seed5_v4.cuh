#pragma once
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include "tma_helpers.cuh"

namespace uni_v4_seed5 {
using namespace uni_v3_ptx;

static constexpr uint32_t R5_MIN = 0x00800u, R5_MAX = 0xFF7FFu, R5_INV = 0xFFFFFu;

__device__ __forceinline__ uint32_t r5_encode(float score) {
  uint32_t bits = __float_as_uint(score);
  if ((bits & 0x7FFFFFFFu) == 0u) bits = 0u;
  const uint32_t ordered = (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
  return (~ordered) >> 12;
}
__device__ __forceinline__ uint32_t r5_pack(uint32_t cp, uint32_t id) {
  return ((cp >> 8) << 20) | (id & 0xFFFFFu);
}
__device__ __forceinline__ int v2_bucket(float x, float inv, float off) {
  const float q = fminf(fmaxf(fmaf(-x, inv, off), 0.f), 255.f);
  // FP32 spacing at 2^23 is one. Rounding down reproduces floor(q).
  return __float_as_uint(__fadd_rd(q, 8388608.f)) & 255u;
}

// seed5_v3: TMA cp.async.bulk stages the 48 KB score row into dynamic SMEM once (4x12 KB chunks with per-chunk mbarriers),
// eliminating 2 redundant L2 sweeps + turning pass-4 scattered __ldg into 30-cycle LDS. hist4 fits 4 CTAs/SM.
template<bool Wide>
__device__ __forceinline__ void emit(uint8_t* values, int32_t* words, int i, uint32_t cp, int key, float x) {
  if constexpr (Wide) {
    reinterpret_cast<uint16_t*>(values)[i] = uint16_t(key);
    words[i] = __float_as_int(x);
  } else {
    values[i] = uint8_t(cp);
    words[i] = int32_t(r5_pack(cp, uint32_t(key)));
  }
}

template<bool Wide>
__global__ __launch_bounds__(256, 4) void seed5_v4_kernel(
    const float* __restrict__ scores, int64_t s_stride,
    uint8_t* __restrict__ values, int64_t v_stride,
    int32_t* __restrict__ words, int64_t w_stride,
    int32_t* __restrict__ counts, float* __restrict__ seed_tau, float* __restrict__ safe_tau,
    const int32_t* __restrict__ starts, const int32_t* __restrict__ ends,
    int32_t* __restrict__ fi_lengths, int32_t* __restrict__ err_out,
    const int32_t* __restrict__ live_nk_ptr, int capacity_nk, int seed_n) {
  extern __shared__ __align__(128) uint8_t dyn_smem[];
  float* s_row = reinterpret_cast<float*>(dyn_smem);
  const float4* s_row4 = reinterpret_cast<const float4*>(dyn_smem);
  __shared__ union {
    uint32_t hist4[4][256];
    struct { float eval[256]; int eid[256]; uint16_t kept[2048]; } tail;
  } smem;
  __shared__ __align__(8) uint64_t s_bar[4];
  __shared__ uint32_t s_red[3][8];
  __shared__ float s_tau;
  __shared__ int wsB[8], wsE[8], s_th, s_nb, s_ne, s_off_b, s_off_e, s_bad;
  constexpr uint32_t FULL = 0xffffffffu;

  const int row = gridDim.x - 1 - blockIdx.x;
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
  const float* rptr = scores + int64_t(row) * s_stride;
  if (t == 0) {
    #pragma unroll
    for (int c = 0; c < 4; ++c) mbar_init(&s_bar[c]);
    mbar_fence_init();
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
      mbar_expect_tx(&s_bar[c], 12288u);
      bulk_g2s(s_row + c * 3072, rptr + c * 3072, 12288u, &s_bar[c]);
    }
  }
  const int lnk = live_nk_ptr[0], st = starts[row], en = ends[row];
  const bool meta_ok = (lnk >= seed_n) && (lnk <= capacity_nk) && (st >= 0) && (en >= st) && (en <= lnk);
  for (int i = t; i < 4 * 256; i += 256) smem.hist4[0][i] = 0u;
  __syncthreads();

  float mn = INFINITY, mx = -INFINITY;
  uint32_t rm1 = 0xffffffffu;
  #pragma unroll
  for (int i = 0; i < 12; ++i) {
    if ((i % 3) == 0) mbar_wait_parity(&s_bar[i / 3], 0u);
    float4 v = s_row4[i * 256 + t];
    float xs[4] = {v.x, v.y, v.z, v.w};
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      const uint32_t u = __float_as_uint(xs[j]);
      const uint32_t r = __funnelshift_l(u, u, 1);
      rm1 = min(rm1, r - 1u);
      mn = fminf(mn, xs[j]);
      asm("max.NaN.f32 %0, %1, %2;" : "=f"(mx) : "f"(mx), "f"(xs[j]));
    }
  }
  rm1 = __reduce_min_sync(FULL, rm1);
  const uint32_t omn = __reduce_min_sync(FULL, f32_ord(mn));
  // Promote any NaN to a sentinel above ordered +infinity. Either
  // infinity survives in an extremum. The tiny-value test is unchanged.
  const uint32_t omx = __reduce_max_sync(FULL, isnan(mx) ? 0xffffffffu : f32_ord(mx));
  if (lane == 0) { s_red[0][warp] = rm1; s_red[1][warp] = omn; s_red[2][warp] = omx; }
  __syncthreads();
  const uint32_t M1 = __reduce_min_sync(FULL, s_red[0][lane & 7]);
  const uint32_t OMN = __reduce_min_sync(FULL, s_red[1][lane & 7]);
  const uint32_t OMX = __reduce_max_sync(FULL, s_red[2][lane & 7]);
  const bool any_nan = OMX == 0xffffffffu;
  const bool any_nf = OMX >= 0xff800000u || OMN <= 0x007fffffu;
  const bool any_unsup = M1 < 0x00ffffffu;
  if (t == 0) fi_lengths[row] = 0;
  if (!meta_ok || any_nf) {
    if (t == 0) {
      float bad_t = any_nan ? __uint_as_float(0x7fc00000u) : -INFINITY;
      counts[row] = 0; seed_tau[row] = bad_t; safe_tau[row] = bad_t; err_out[row] = 1;
    }
    return;
  }

  unsigned packed[12];
  bool use_fallback = any_unsup;
  float inv = 0.f, off = 0.f;
  if (!use_fallback) {
    const float bmn = ord_f32(OMN), bmx = ord_f32(OMX);
    float origin = -bmx, span = fmaxf(-bmn - origin, 1e-20f);
    inv = 255.f / span; off = __fmul_rn(-origin, inv);
    uint32_t im = __float_as_uint(inv) & 0x7fffffffu;
    if (!(isfinite(origin) && isfinite(off) && inv > 0.f && im >= 0x00800000u && im < 0x7f800000u)) use_fallback = true;
    else if (!(isfinite(fmaf(-bmx, inv, off)) && isfinite(fmaf(-bmn, inv, off)))) use_fallback = true;
  }

  if (!use_fallback) {
    #pragma unroll
    for (int i = 0; i < 12; ++i) {
      float4 v = s_row4[i * 256 + t];
      int a=v2_bucket(v.x, inv, off), b=v2_bucket(v.y, inv, off);
      int c=v2_bucket(v.z, inv, off), d=v2_bucket(v.w, inv, off);
      packed[i] = a | (b << 8) | (c << 16) | (unsigned(d) << 24);
      atomicAdd(&smem.hist4[warp >> 1][a], 1u);
      atomicAdd(&smem.hist4[warp >> 1][b], 1u);
      atomicAdd(&smem.hist4[warp >> 1][c], 1u);
      atomicAdd(&smem.hist4[warp >> 1][d], 1u);
    }
    __syncthreads();
    int h = 0;
    #pragma unroll
    for (int c = 0; c < 4; ++c) h += int(smem.hist4[c][t]);
    int inc = h;
    #pragma unroll
    for (int d = 1; d < 32; d <<= 1) { int z = __shfl_up_sync(FULL, inc, d); if (lane >= d) inc += z; }
    if (lane == 31) wsB[warp] = inc;
    __syncthreads();
    int base = 0;
    #pragma unroll
    for (int w = 0; w < warp; ++w) base += wsB[w];
    int incl = base + inc, excl = incl - h;
    if (excl < 2048 && 2048 <= incl) { s_th = t; s_nb = excl; s_ne = h; }
    __syncthreads();
    if (s_ne > 256) use_fallback = true;
  }
  if (!use_fallback) {
    const int th = s_th, nb = s_nb;
    uint32_t bl = 0u, bh = 0u, ll = 0u, lh = 0u;
    const unsigned limits = 0x01010101u * th;
    #pragma unroll
    for (int i = 0; i < 12; ++i) {
      const uint32_t below = __vsetltu4(packed[i], limits);
      const uint32_t bound = __vsetleu4(packed[i], limits);
      const unsigned left = ((below * 0x01020408u) >> 24) & 15u;
      const unsigned kept = ((bound * 0x01020408u) >> 24) & 15u;
      if (i<8) { bl |= left << (4*i); ll |= kept << (4*i); }
      else { bh |= left << (4*i-32); lh |= kept << (4*i-32); }
    }
    const int cb = __popc(bl) + __popc(bh);
    const int ce = __popc(ll & ~bl) + __popc(lh & ~bh);
    int prefix = cb | (ce << 16);
    #pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const int other = __shfl_up_sync(FULL, prefix, d);
      if (lane >= d) prefix += other;
    }
    if (lane == 31) wsB[warp] = prefix;
    __syncthreads();
    // At most 12288 indices. Lower 16 bits cannot carry into the tie count.
    const int warp_total = wsB[lane & 7];
    const int warps_before = __reduce_add_sync(FULL, lane < warp ? warp_total : 0);
    const int total = __reduce_add_sync(FULL, lane < 8 ? warp_total : 0);
    const int first = warps_before + prefix - (cb | (ce << 16));
    int pre_b = first & 65535, pre_e = first >> 16;
    const bool mismatch = total != (nb | (s_ne << 16));
    bool bad_rec = mismatch;
    uint8_t* vrow = values + int64_t(row) * v_stride;
    int32_t* wrow = words + int64_t(row) * w_stride;
    if (!mismatch) {
      // Iterate the two sets independently in the original thread/bit order.
      // meta_ok established 0 <= st <= en <= lnk. Every finite FP32 value
      // encodes in [R5_MIN,R5_MAX], and this row has passed the finite test.
      #pragma unroll
      for (int half = 0; half < 2; ++half) {
        const uint32_t won = half ? bh : bl;
        const uint32_t edge = (half ? lh : ll) & ~won;
        for (uint32_t m = won; m; m &= m - 1u) {
          const int bit = half * 32 + __ffs(m) - 1;
          const int id = (bit >> 2) * 1024 + t * 4 + (bit & 3);
          bad_rec |= unsigned(id - st) >= unsigned(en - st);
          smem.tail.kept[pre_b++] = uint16_t(id);
        }
        for (uint32_t m = edge; m; m &= m - 1u) {
          const int bit = half * 32 + __ffs(m) - 1;
          const int id = (bit >> 2) * 1024 + t * 4 + (bit & 3);
          smem.tail.eval[pre_e] = s_row[id];
          smem.tail.eid[pre_e++] = id;
        }
      }
    }
    if (__syncthreads_or(bad_rec)) use_fallback = true;
    else {
      // Gather compacted ranks in order and issue consecutive stores.
      #pragma unroll
      for (int i = t; i < 2048; i += 256) {
        if (i < nb) {
          const int key = smem.tail.kept[i];
          const float x = s_row[key];
          emit<Wide>(vrow, wrow, i, r5_encode(x), key, x);
        }
      }
      const int ne = s_ne, needed = 2048 - nb;
      bool e_bad = false;
      // Split one candidate's comparisons across adjacent lanes. The
      // original compacted slot remains the tie breaker in every team.
      const int shift = int(ne <= 128) + int(ne <= 64) + int(ne <= 32);
      const int team = 1 << shift, edge = t >> shift, part = t & (team - 1);
      const unsigned active = __ballot_sync(FULL, edge < ne);
      if (edge < ne) {
        const float kt = smem.tail.eval[edge];
        int rank = 0;
        #pragma unroll 4
        for (int j = part; j < ne; j += team) {
          const float kj = smem.tail.eval[j];
          rank += int(kj > kt) + int((kj == kt) & (j < edge));
        }
        for (int d = 1; d < team; d <<= 1)
          rank += __shfl_xor_sync(active, rank, d);
        if (part == 0 && rank < needed) {
          const int id = smem.tail.eid[edge];
          const uint32_t cp = r5_encode(kt);
          if (id < st || id >= en || id >= seed_n || id >= lnk || !isfinite(kt) || cp < R5_MIN || cp > R5_MAX) e_bad = true;
          else {
            emit<Wide>(vrow, wrow, nb + rank, cp, id, kt);
          }
          if (rank == needed - 1) s_tau = kt;
        }
      }
      if (__syncthreads_or(e_bad)) {
        if (t == 0) { counts[row] = 0; seed_tau[row] = s_tau; safe_tau[row] = s_tau; err_out[row] = 1; }
        return;
      }
      if (t == 0) {
        const uint32_t tcp = r5_encode(s_tau);
        const bool tau_ok = isfinite(s_tau) && tcp >= R5_MIN && tcp <= R5_MAX;
        counts[row] = tau_ok ? 2048 : 0; seed_tau[row] = s_tau;
        safe_tau[row] = s_tau; err_out[row] = tau_ok ? 0 : 1;
      }
      return;
    }
  }

  // Exact 4-pass IEEE-ordered radix Top-2048 fallback (verbatim from o6_seed5_sm100.cuh, hist4)
  uint32_t prefix = 0u, mask = 0u;
  int rem = 2048;
  for (int pass = 0; pass < 4; ++pass) {
    int shift = 24 - pass * 8;
    for (int i = t; i < 4 * 256; i += 256) smem.hist4[0][i] = 0u;
    __syncthreads();
    for (int idx = t; idx < seed_n; idx += 256) {
      float fv = (idx < 12288) ? s_row[idx] : rptr[idx];
      uint32_t u = f32_ord(fv);
      if ((u & mask) == prefix) atomicAdd(&smem.hist4[warp >> 1][(u >> shift) & 0xffu], 1u);
    }
    __syncthreads();
    if (t == 0) {
      int acc = 0, chosen = 0;
      for (int b = 255; b >= 0; --b) {
        int cnt = 0;
        #pragma unroll
        for (int c = 0; c < 4; ++c) cnt += int(smem.hist4[c][b]);
        if (acc + cnt >= rem) { chosen = b; s_nb = acc; break; }
        acc += cnt;
      }
      s_th = chosen;
    }
    __syncthreads();
    rem -= s_nb; prefix |= (uint32_t(s_th) << shift); mask |= (0xffu << shift);
  }
  if (t == 0) { s_off_b = 0; s_off_e = 0; s_bad = 0; }
  __syncthreads();
  for (int base = 0; base < seed_n; base += 256) {
    int idx = base + t;
    float sv = (idx < seed_n) ? ((idx < 12288) ? s_row[idx] : rptr[idx]) : -INFINITY;
    uint32_t u = (idx < seed_n) ? f32_ord(sv) : 0u;
    bool is_gt = (idx < seed_n) && (u > prefix);
    bool is_eq = (idx < seed_n) && (u == prefix);
    int slot = -1;
    if (is_gt) slot = atomicAdd(&s_off_b, 1);
    uint32_t eq_m = __ballot_sync(FULL, is_eq);
    if (lane == 0) wsE[warp] = __popc(eq_m);
    __syncthreads();
    if (is_eq) {
      int bef = s_off_e;
      #pragma unroll
      for (int w = 0; w < warp; ++w) bef += wsE[w];
      bef += __popc(eq_m & ((1u << lane) - 1u));
      if (bef < rem) slot = (2048 - rem) + bef;
    }
    __syncthreads();
    if (t == 0) {
      int step_e = 0;
      #pragma unroll
      for (int w = 0; w < 8; ++w) step_e += wsE[w];
      s_off_e += step_e;
    }
    __syncthreads();
    if (slot >= 0 && slot < 2048) {
      uint32_t cp = r5_encode(sv);
      bool ok = isfinite(sv) && __float_as_uint(sv) != 0x80000000u && cp >= R5_MIN && cp <= R5_MAX && idx >= st && idx < en && idx < lnk;
      if (!ok) { cp = R5_INV; atomicOr(&s_bad, 1); }
      emit<Wide>(values + int64_t(row) * v_stride, words + int64_t(row) * w_stride, slot, cp, idx, sv);
    }
  }
  __syncthreads();
  if (t == 0) {
    float tv = ord_f32(prefix); uint32_t tcp = r5_encode(tv);
    bool ok = (s_bad == 0) && isfinite(tv) && __float_as_uint(tv) != 0x80000000u && tcp >= R5_MIN && tcp <= R5_MAX;
    counts[row] = ok ? 2048 : 0; seed_tau[row] = tv;
    safe_tau[row] = tv;
    err_out[row] = ok ? 0 : 1;
  }
}

template<bool Wide>
inline void launch_seed5_v4(
    torch::Tensor scores, torch::Tensor values, torch::Tensor words,
    torch::Tensor counts, torch::Tensor seed_tau, torch::Tensor safe_tau,
    torch::Tensor starts, torch::Tensor ends, torch::Tensor fi_lengths,
    torch::Tensor err_out, torch::Tensor live_nk, int64_t capacity_nk, int64_t seed_n) {
  c10::cuda::CUDAGuard guard(scores.device());
  int rows = int(scores.size(0));
  TORCH_CHECK(scores.stride(1) == 1 && scores.size(1) >= 12288 && (scores.stride(0) % 4) == 0 &&
              (reinterpret_cast<uintptr_t>(scores.data_ptr()) % 16) == 0,
              "seed5_v4: 16B-aligned [rows, >=12288] logits");
  if constexpr (Wide) TORCH_CHECK(values.stride(0) % 2 == 0 && values.size(1) >= 4096 && seed_n == 12288);
  static bool attr_set[16] = {false};
  int dev = scores.device().index();
  if (dev >= 0 && dev < 16 && !attr_set[dev]) {
    AT_CUDA_CHECK(cudaFuncSetAttribute(seed5_v4_kernel<Wide>, cudaFuncAttributeMaxDynamicSharedMemorySize, 49152));
    AT_CUDA_CHECK(cudaFuncSetAttribute(seed5_v4_kernel<Wide>, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
    attr_set[dev] = true;
  }
  seed5_v4_kernel<Wide><<<rows, 256, 49152, at::cuda::getCurrentCUDAStream()>>>(
      scores.data_ptr<float>(), scores.stride(0),
      values.data_ptr<uint8_t>(), values.stride(0),
      words.data_ptr<int32_t>(), words.stride(0),
      counts.data_ptr<int32_t>(), seed_tau.data_ptr<float>(), safe_tau.data_ptr<float>(),
      starts.data_ptr<int32_t>(), ends.data_ptr<int32_t>(),
      fi_lengths.data_ptr<int32_t>(), err_out.data_ptr<int32_t>(),
      live_nk.data_ptr<int32_t>(), int(capacity_nk), int(seed_n));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace uni_v3_seed5
