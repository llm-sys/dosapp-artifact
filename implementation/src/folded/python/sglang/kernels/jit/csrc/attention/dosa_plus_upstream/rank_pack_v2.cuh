#pragma once
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include "tma_helpers.cuh"

namespace uni_v3_rank_pack {
using namespace uni_v3_ptx;

// Reset all mutable counters inside the graph, including repeated replays
// that reuse the same query operands. No separate attempted memset is needed.
struct ReplayState {
  int32_t *pool_head, *status, *solo_n, *common_n, *solo_counts, *common_counts;
  int32_t *error, *seed_err, *replay_work, *attempted, *ext_err, *gain;
};

__global__ __launch_bounds__(256, 4) void clear_live_table_v2_kernel(
    int32_t* __restrict__ table, int64_t stride, const int32_t* __restrict__ live_nk,
    ReplayState state, int q_rows, int total_rows, int cap, int seed) {
  const int nk = live_nk[0];
  const bool invalid = nk < seed || nk > cap;
  const int tid = blockIdx.x * 256 + threadIdx.x;
  if (tid == 0) {
    *state.pool_head = 0;
    *state.status = invalid ? 2 : 0;
    *state.solo_n = *state.common_n = 0;
    *state.ext_err = 0;
    state.gain[0] = state.gain[1] = 0;
  }
  for (int r = tid; r < q_rows; r += gridDim.x * 256) {
    state.solo_counts[r] = 0;
    if (r < q_rows / 4) state.common_counts[r] = 0;
    state.error[r] = int(invalid);
    state.seed_err[r] = state.replay_work[r] = state.attempted[r] = 0;
  }
  if (invalid || !total_rows) return;
  const int cols = (nk - seed + 127) / 128;
  // Short contexts have only a few dozen int4s per row. Assign a warp
  // per row there, while retaining a whole CTA for longer rows.
  const int team = cols <= 256 ? 32 : 256;
  const int lane = threadIdx.x % team;
  const int teams = 256 / team;
  const int vecs = (stride % 4 == 0) ? cols / 4 : 0;
  const int4 fill = make_int4(-1, -1, -1, -1);
  for (int r = blockIdx.x * teams + threadIdx.x / team; r < total_rows; r += gridDim.x * teams) {
    int32_t* row_ptr = table + int64_t(r) * stride;
    for (int v = lane; v < vecs; v += team)
      reinterpret_cast<int4*>(row_ptr)[v] = fill;
    for (int c = 4 * vecs + lane; c < cols; c += team)
      row_ptr[c] = -1;
  }
}

// Variant A: single-scan (cuts 2 barriers), uint4 scan_fine copy, 4 CTAs/SM, NO keep_words zeroing (done in-stream).
__global__ __launch_bounds__(256, 4) void selected_rank_and_pack_v2a_kernel(
    const float* __restrict__ scores, const int64_t* __restrict__ sample_ids,
    const int32_t* __restrict__ starts, const int32_t* __restrict__ ends,
    const int32_t* __restrict__ live_nk, float* __restrict__ tau_out,
    const uint8_t* __restrict__ g_fine, const float* __restrict__ g_scale,
    const uint8_t* __restrict__ l_fine, const float* __restrict__ l_scale,
    uint8_t* __restrict__ scan_fine, float* __restrict__ scan_tau,
    int rows, int scan_padded, int target_k, int capacity) {
  __shared__ uint32_t s_hist32[8][256];
  __shared__ uint32_t s_cdf[512], s_cnt[512];
  __shared__ float s_lo[8], s_hi[8];
  __shared__ int s_tot[8], s_ws[8], s_ix[8];

  const int row = blockIdx.x, t = threadIdx.x, lane = t & 31, warp = t >> 5;
  const int nk = min(max(live_nk[0], 12288), capacity);
  const int a = starts[row], b = ends[row];
  float vals[16];
  uint32_t vmask = 0u;
  int my_tot = 0;
  float lo = INFINITY, hi = -INFINITY;
  const float* r_scores = scores + int64_t(row) * 4096;
  #pragma unroll
  for (int k = 0; k < 16; ++k) {
    const int pos = k * 256 + t;
    const float sv = r_scores[pos];
    vals[k] = sv;
    const int64_t id = __ldg(sample_ids + pos);
    if ((id < 12288) || (id >= a && id < b)) {
      vmask |= (1u << k);
      ++my_tot;
      lo = fminf(lo, sv);
      hi = fmaxf(hi, sv);
    }
  }
  my_tot = __reduce_add_sync(0xffffffffu, my_tot);
  #pragma unroll
  for (int d = 16; d > 0; d >>= 1) {
    lo = fminf(lo, __shfl_xor_sync(0xffffffffu, lo, d));
    hi = fmaxf(hi, __shfl_xor_sync(0xffffffffu, hi, d));
  }
  if (lane == 0) { s_tot[warp] = my_tot; s_lo[warp] = lo; s_hi[warp] = hi; }
  #pragma unroll
  for (int w = 0; w < 8; ++w) s_hist32[w][t] = 0u;
  __syncthreads();
  int total = 0; lo = INFINITY; hi = -INFINITY;
  #pragma unroll
  for (int w = 0; w < 8; ++w) { total += s_tot[w]; lo = fminf(lo, s_lo[w]); hi = fmaxf(hi, s_hi[w]); }
  const float target = fminf(float(total), fmaxf(1.0f, ptx_div_full(float(target_k) * 4096.0f, float(nk))));
  const float step = fmaxf(ptx_div_full(__fsub_rn(hi, lo), 512.0f), 1.0e-10f);
  #pragma unroll
  for (int k = 0; k < 16; ++k) {
    if ((vmask >> k) & 1u) {
      const float q = ptx_div_full(__fsub_rn(vals[k], lo), step);
      const int bin = !(q > 0.0f) ? 0 : (q >= 511.0f ? 511 : __float2int_rz(q));
      atomicAdd(&s_hist32[warp][bin >> 1], (bin & 1) ? 0x10000u : 1u);
    }
  }
  __syncthreads();
  // Single-scan over packed 16-bit pairs (2*t, 2*t+1): eliminates 2 barriers and half the scan work.
  uint32_t p = 0u;
  #pragma unroll
  for (int w = 0; w < 8; ++w) p += s_hist32[w][t];
  const int cA = int(p & 0xffffu), cB = int(p >> 16), pair = cA + cB;
  int inc = pair;
  #pragma unroll
  for (int d = 1; d < 32; d <<= 1) { int z = __shfl_up_sync(0xffffffffu, inc, d); if (lane >= d) inc += z; }
  if (lane == 31) s_ws[warp] = inc;
  __syncthreads();
  int wbase = 0;
  #pragma unroll
  for (int w = 0; w < warp; ++w) wbase += s_ws[w];
  const int excl = wbase + inc - pair;
  const int cdfA = excl + cA, cdfB = excl + pair;
  s_cnt[2 * t] = uint32_t(cA); s_cnt[2 * t + 1] = uint32_t(cB);
  s_cdf[2 * t] = uint32_t(cdfA); s_cdf[2 * t + 1] = uint32_t(cdfB);
  const float thresh = __fsub_rn(float(total), target);
  int my_ix = (float(cdfA) >= thresh) ? (2 * t) : ((float(cdfB) >= thresh) ? (2 * t + 1) : 511);
  my_ix = __reduce_min_sync(0xffffffffu, my_ix);
  if (lane == 0) s_ix[warp] = my_ix;
  __syncthreads();
  int ix = s_ix[0];
  #pragma unroll
  for (int w = 1; w < 8; ++w) ix = min(ix, s_ix[w]);
  const int count = int(s_cnt[ix]), upper = total - int(s_cdf[ix]);
  const float frac = fminf(fmaxf(ptx_div_full(__fsub_rn(float(upper + count), target), float(max(count, 1))), 0.0f), 1.0f);
  const float tau = __fadd_rn(lo, __fmul_rn(__fadd_rn(float(ix), frac), step));
  if (t == 0) tau_out[row] = tau;

  const bool is_loc = (row & 3) >= 2;
  if (t < 32) {
    const int s = t >> 3, v = t & 7;
    const uint4 fv = is_loc
        ? reinterpret_cast<const uint4*>(l_fine + int64_t(row * 4 + s) * 128)[v]
        : reinterpret_cast<const uint4*>(g_fine + int64_t(row) * 128)[v];
    reinterpret_cast<uint4*>(scan_fine + int64_t(s * scan_padded + row) * 128)[v] = fv;
  }
  if (t < 4) {
    const float sc = is_loc ? l_scale[int64_t(row * 4 + t) * 4] : g_scale[int64_t(row) * 4];
    scan_tau[int64_t(t) * scan_padded + row] = __fdiv_rn(tau, sc);
  }
  if (row == rows - 1 && scan_padded > rows) {
    for (int q = rows; q < scan_padded; ++q) {
      if (t < 128) for (int s = 0; s < 4; ++s) scan_fine[int64_t(s * scan_padded + q) * 128 + t] = 0u;
      if (t < 4) scan_tau[int64_t(t) * scan_padded + q] = INFINITY;
    }
  }
}

// Variant B: persistent grid (4*numSMs) + double-buffered TMA bulk prefetch of scores/fine/scale + single-scan.
__global__ __launch_bounds__(256, 4) void selected_rank_and_pack_v2b_kernel(
    const float* __restrict__ scores, const int64_t* __restrict__ sample_ids,
    const int32_t* __restrict__ starts, const int32_t* __restrict__ ends,
    const int32_t* __restrict__ live_nk, float* __restrict__ tau_out,
    const uint8_t* __restrict__ g_fine, const float* __restrict__ g_scale,
    const uint8_t* __restrict__ l_fine, const float* __restrict__ l_scale,
    uint8_t* __restrict__ scan_fine, float* __restrict__ scan_tau,
    int rows, int scan_padded, int target_k, int capacity) {
  __shared__ __align__(128) float s_sc[2][4096];
  __shared__ __align__(128) uint8_t s_fn[2][512];
  __shared__ __align__(16) float s_sl[2][16];
  __shared__ __align__(8) uint64_t s_bar[2];
  __shared__ uint32_t s_hist32[8][256];
  __shared__ float s_lo[8], s_hi[8];
  __shared__ int s_tot[8], s_ws[8];

  const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
  auto issue = [&](int r, int b) {
    const bool loc = (r & 3) >= 2;
    const uint32_t fb = loc ? 512u : 128u;
    const uint32_t sb = loc ? 64u : 16u;
    mbar_expect_tx(&s_bar[b], 16384u + fb + sb);
    bulk_g2s(s_sc[b], scores + int64_t(r) * 4096, 16384u, &s_bar[b]);
    bulk_g2s(s_fn[b], loc ? (l_fine + int64_t(r) * 512) : (g_fine + int64_t(r) * 128), fb, &s_bar[b]);
    bulk_g2s(s_sl[b], loc ? (l_scale + int64_t(r) * 16) : (g_scale + int64_t(r) * 4), sb, &s_bar[b]);
  };
  if (t == 0) {
    mbar_init(&s_bar[0]);
    mbar_init(&s_bar[1]);
    mbar_fence_init();
    if (int(blockIdx.x) < rows) issue(int(blockIdx.x), 0);
  }
  __syncthreads();
  const int nk = min(max(live_nk[0], 12288), capacity);
  int32_t sid[16];
  #pragma unroll
  for (int k = 0; k < 16; ++k) {
    int64_t id = __ldg(sample_ids + k * 256 + t);
    sid[k] = (id < 0) ? -1 : (id > (1LL << 30) ? (1 << 30) : int32_t(id));
  }
  const float requested = ptx_div_full(float(target_k) * 4096.0f, float(nk));
  int it = 0;
  for (int row = int(blockIdx.x); row < rows; row += int(gridDim.x), ++it) {
    const int b = it & 1;
    if (t == 0 && row + int(gridDim.x) < rows) {
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      issue(row + int(gridDim.x), b ^ 1);
    }
    const int a = starts[row], end_r = ends[row];
    #pragma unroll
    for (int w = 0; w < 8; ++w) s_hist32[w][t] = 0u;
    mbar_wait_parity(&s_bar[b], uint32_t((it >> 1) & 1));
    const float* r_scores = s_sc[b];
    float vals[16];
    uint32_t vmask = 0u;
    float lo = INFINITY, hi = -INFINITY;
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
      const float sv = r_scores[k * 256 + t];
      vals[k] = sv;
      const int32_t id = sid[k];
      if ((id < 12288) || (id >= a && id < end_r)) {
        vmask |= (1u << k);
        lo = fminf(lo, sv);
        hi = fmaxf(hi, sv);
      }
    }
    // fminf/fmaxf with +/-infinity initializers never leave NaNs.
    // Keep -0 below +0 rather than using f32_ord's canonicalized zero.
    auto key = [](float x) {
      const uint32_t u = __float_as_uint(x);
      return (u >> 31) ? ~u : (u ^ 0x80000000u);
    };
    const int my_tot = __reduce_add_sync(0xffffffffu, __popc(vmask));
    const uint32_t mn = __reduce_min_sync(0xffffffffu, key(lo));
    const uint32_t mx = __reduce_max_sync(0xffffffffu, key(hi));
    if (lane == 0) { s_tot[warp] = my_tot; s_lo[warp] = ord_f32(mn); s_hi[warp] = ord_f32(mx); }
    __syncthreads();
    int total = 0; lo = INFINITY; hi = -INFINITY;
    #pragma unroll
    for (int w = 0; w < 8; ++w) { total += s_tot[w]; lo = fminf(lo, s_lo[w]); hi = fmaxf(hi, s_hi[w]); }
    const float target = fminf(float(total), fmaxf(1.0f, requested));
    const float step = fmaxf(ptx_div_full(__fsub_rn(hi, lo), 512.0f), 1.0e-10f);
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
      if ((vmask >> k) & 1u) {
        const float q = ptx_div_full(__fsub_rn(vals[k], lo), step);
        const int bin = !(q > 0.0f) ? 0 : (q >= 511.0f ? 511 : __float2int_rz(q));
        atomicAdd(&s_hist32[warp][bin >> 1], (bin & 1) ? 0x10000u : 1u);
      }
    }
    __syncthreads();
    uint32_t p = 0u;
    #pragma unroll
    for (int w = 0; w < 8; ++w) p += s_hist32[w][t];
    const int cA = int(p & 0xffffu), cB = int(p >> 16), pair = cA + cB;
    int inc = pair;
    #pragma unroll
    for (int d = 1; d < 32; d <<= 1) { int z = __shfl_up_sync(0xffffffffu, inc, d); if (lane >= d) inc += z; }
    if (lane == 31) s_ws[warp] = inc;
    __syncthreads();
    int wbase = 0;
    #pragma unroll
    for (int w = 0; w < warp; ++w) wbase += s_ws[w];
    const int excl = wbase + inc - pair;
    const int cdfA = excl + cA, cdfB = excl + pair;
    // The first inclusive CDF crossing belongs to exactly one pair.
    // When the rank is zero, choose bin 0 even when that bin is empty.
    const float thresh = __fsub_rn(float(total), target);
    const bool owns = (t == 0 || float(excl) < thresh) && float(cdfB) >= thresh;
    const uint32_t owners = __ballot_sync(0xffffffffu, owns);
    const bool is_loc = (row & 3) >= 2;
    if (owners) {
      const int src = __ffs(owners) - 1;
      const bool first = float(cdfA) >= thresh;
      const int ix = __shfl_sync(0xffffffffu, first ? 2*t : 2*t+1, src);
      const int count = __shfl_sync(0xffffffffu, first ? cA : cB, src);
      const int upper = total - __shfl_sync(0xffffffffu, first ? cdfA : cdfB, src);
      const float frac = fminf(fmaxf(ptx_div_full(__fsub_rn(float(upper + count), target), float(max(count, 1))), 0.0f), 1.0f);
      const float tau = __fadd_rn(lo, __fmul_rn(__fadd_rn(float(ix), frac), step));
      if (lane == 0) tau_out[row] = tau;
      if (lane < 4) {
        const float sc = is_loc ? s_sl[b][lane * 4] : s_sl[b][0];
        scan_tau[int64_t(lane) * scan_padded + row] = __fdiv_rn(tau, sc);
      }
    }
    if (t < 32) {
      const int s = t >> 3, v = t & 7;
      const uint4 fv = is_loc
          ? reinterpret_cast<const uint4*>(s_fn[b] + s * 128)[v]
          : reinterpret_cast<const uint4*>(s_fn[b])[v];
      reinterpret_cast<uint4*>(scan_fine + int64_t(s * scan_padded + row) * 128)[v] = fv;
    }
    if (row == rows - 1 && scan_padded > rows) {
      for (int q = rows; q < scan_padded; ++q) {
        if (t < 128) for (int s = 0; s < 4; ++s) scan_fine[int64_t(s * scan_padded + q) * 128 + t] = 0u;
        if (t < 4) scan_tau[int64_t(t) * scan_padded + q] = INFINITY;
      }
    }
    __syncthreads();
  }
}

inline void launch_rank_pack_v2(
    torch::Tensor scores, torch::Tensor sample_ids,
    torch::Tensor starts, torch::Tensor ends, torch::Tensor live_nk, torch::Tensor tau_out,
    torch::Tensor g_fine, torch::Tensor g_scale, torch::Tensor l_fine, torch::Tensor l_scale,
    torch::Tensor scan_fine, torch::Tensor scan_tau, torch::Tensor keep_words,
    int64_t rows, int64_t scan_padded, int64_t target_k, int64_t cap, bool persistent, bool zero_words = true) {
  c10::cuda::CUDAGuard guard(scores.device());
  auto stream = at::cuda::getCurrentCUDAStream();
  TORCH_CHECK(cap <= (1 << 29), "rank_pack_v2: capacity bound");
  if (zero_words)
    AT_CUDA_CHECK(cudaMemsetAsync(keep_words.data_ptr(), 0, size_t(keep_words.numel()) * sizeof(int32_t), stream));
  auto al16 = [](const torch::Tensor& x) { return (reinterpret_cast<uintptr_t>(x.data_ptr()) & 15u) == 0u; };
  const bool can_tma = persistent && al16(scores) && al16(g_fine) && al16(l_fine) && al16(g_scale) && al16(l_scale) && al16(scan_fine);
  if (can_tma) {
    int sm_count = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
    int grid = std::min(int(rows), sm_count * 4);
    selected_rank_and_pack_v2b_kernel<<<grid, 256, 0, stream>>>(
        scores.data_ptr<float>(), sample_ids.data_ptr<int64_t>(),
        starts.data_ptr<int32_t>(), ends.data_ptr<int32_t>(),
        live_nk.data_ptr<int32_t>(), tau_out.data_ptr<float>(),
        g_fine.data_ptr<uint8_t>(), g_scale.data_ptr<float>(),
        l_fine.data_ptr<uint8_t>(), l_scale.data_ptr<float>(),
        scan_fine.data_ptr<uint8_t>(), scan_tau.data_ptr<float>(),
        int(rows), int(scan_padded), int(target_k), int(cap));
  } else {
    selected_rank_and_pack_v2a_kernel<<<int(rows), 256, 0, stream>>>(
        scores.data_ptr<float>(), sample_ids.data_ptr<int64_t>(),
        starts.data_ptr<int32_t>(), ends.data_ptr<int32_t>(),
        live_nk.data_ptr<int32_t>(), tau_out.data_ptr<float>(),
        g_fine.data_ptr<uint8_t>(), g_scale.data_ptr<float>(),
        l_fine.data_ptr<uint8_t>(), l_scale.data_ptr<float>(),
        scan_fine.data_ptr<uint8_t>(), scan_tau.data_ptr<float>(),
        int(rows), int(scan_padded), int(target_k), int(cap));
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template<bool ClearPages>
inline void launch_clear_live_table_v2(
    torch::Tensor table, torch::Tensor live_nk, torch::Tensor ext_err, torch::Tensor gain,
    torch::Tensor pool_head, torch::Tensor status, torch::Tensor solo_n, torch::Tensor common_n,
    torch::Tensor solo_counts, torch::Tensor common_counts, torch::Tensor error,
    torch::Tensor seed_err, torch::Tensor replay_work, torch::Tensor attempted,
    int64_t cap, int64_t seed_len) {
  c10::cuda::CUDAGuard guard(table.device());
  auto stream = at::cuda::getCurrentCUDAStream();
  int sm_count = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
  const int total_rows = ClearPages ? int(table.size(0)) : 0;
  const int work = ClearPages ? total_rows : int((error.numel() + 255) / 256);
  int blocks = std::min(work, sm_count * 4);
  ReplayState state{pool_head.data_ptr<int32_t>(), status.data_ptr<int32_t>(),
                    solo_n.data_ptr<int32_t>(), common_n.data_ptr<int32_t>(),
                    solo_counts.data_ptr<int32_t>(), common_counts.data_ptr<int32_t>(),
                    error.data_ptr<int32_t>(), seed_err.data_ptr<int32_t>(),
                    replay_work.data_ptr<int32_t>(), attempted.data_ptr<int32_t>(),
                    ext_err.data_ptr<int32_t>(), reinterpret_cast<int32_t*>(gain.data_ptr())};
  clear_live_table_v2_kernel<<<blocks, 256, 0, stream>>>(
      table.data_ptr<int32_t>(), table.stride(0), live_nk.data_ptr<int32_t>(),
      state, int(error.numel()), total_rows, int(cap), int(seed_len));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace uni_v3_rank_pack
