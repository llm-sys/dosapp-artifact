#pragma once
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include "tma_helpers.cuh"

namespace uni_v3_focus {
using namespace uni_v3_ptx;

// Global focus+pack v2: Warp 0 runs the entire 512-element REDUX cut + parallel bits prefetch with ZERO cut-loop barriers;
// Warps 1-3 concurrently zero the unused local row and cp.async Q -> s_q. Exact match to agy_focus_pack_sm100.cuh.
template <int H>
__global__ __launch_bounds__(128, 8) void focus_pack_global_v2_kernel(
    const float* __restrict__ scores, const int64_t* __restrict__ bits, float* __restrict__ rates,
    const uint8_t* __restrict__ q_u8, const float* __restrict__ weights,
    uint8_t* __restrict__ fine, float* __restrict__ scale_out, int32_t* __restrict__ hint_out,
    const int32_t* __restrict__ ends, int32_t* __restrict__ ext_error, bool check_ends) {
  __shared__ __align__(16) uint8_t s_q[H * 128];
  __shared__ float s_rt[H], s_wr[H], s_max_vec[4];
  __shared__ int s_bg, s_hw_ok;

  const int pid = blockIdx.x, t = threadIdx.x, lane = t & 31, warp = t >> 5;
  const int row = (pid >> 1) * 4 + (pid & 1);
  const int unused = (pid >> 1) * 4 + 2 + (pid & 1);
  if (warp >= 1) {
    const int lt = t - 32;  // 0..95
    if (check_ends && lt == 0) {
      int en = ends[row];
      if (en < 12288 || en > 1048576) atomicOr(ext_error, 512);
    }
    if (lt == 0) { hint_out[unused] = 0; s_hw_ok = 1; }
    if (lt < 4) scale_out[int64_t(unused) * 4 + lt] = 1.0f;
    if (lt < H) rates[int64_t(unused) * H + lt] = 0.0f;
    for (int i = lt; i < 128; i += 96) fine[int64_t(unused) * 128 + i] = 0u;
    const uint8_t* qsrc = q_u8 + int64_t(row) * H * 128;
    for (int c = lt; c < H * 8; c += 96) {
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                   :: "r"(smem_u32(s_q + c * 16)), "l"(qsrc + c * 16) : "memory");
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
  } else {
    // Warp 0 owns all 512 scores (4 float4 loads per lane = 16 floats per lane), zero CTA barriers in cut loop.
    const int64_t s_base = int64_t(row) * 512;
    float r[16];
    uint32_t key[16];
    uint32_t fin_m = 0u;
    int my_valid = 0, my_bad = 0;
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
      float4 rv = reinterpret_cast<const float4*>(scores + s_base)[g * 32 + lane];
      float xs[4] = {rv.x, rv.y, rv.z, rv.w};
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int k = g * 4 + j;
        r[k] = xs[j];
        const bool fin = fabsf(xs[j]) < INFINITY;
        if (fin) fin_m |= (1u << k);
        key[k] = fin ? f32_ord(xs[j]) : 0u;
        my_valid += int(fin);
        my_bad += int(isnan(xs[j]) || (xs[j] == INFINITY));
      }
    }
    my_valid = __reduce_add_sync(0xffffffffu, my_valid);
    my_bad = __reduce_add_sync(0xffffffffu, my_bad);
    int rem = max(1, (my_valid * 2 + 99) / 100);
    uint32_t alive = fin_m;
    float cut = -INFINITY;
    #pragma unroll 1
    for (int it = 0; it < 11; ++it) {
      uint32_t m = 0u;
      #pragma unroll
      for (int k = 0; k < 16; ++k) m = max(m, ((alive >> k) & 1u) ? key[k] : 0u);
      m = __reduce_max_sync(0xffffffffu, m);
      if (m == 0u) break;
      int my_eq = 0;
      #pragma unroll
      for (int k = 0; k < 16; ++k) {
        if (((alive >> k) & 1u) && key[k] == m) { alive &= ~(1u << k); ++my_eq; }
      }
      const int eq = __reduce_add_sync(0xffffffffu, my_eq);
      if (rem <= eq) { cut = ord_f32(m); break; }
      rem -= eq;
    }
    uint32_t fmask = 0u;
    #pragma unroll
    for (int k = 0; k < 16; ++k) if (((fin_m >> k) & 1u) && r[k] >= cut) fmask |= (1u << k);
    const int den = __reduce_add_sync(0xffffffffu, __popc(fmask));
    uint32_t blo[16], bhi[(H == 64) ? 16 : 1];
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
      const int64_t e = s_base + (k >> 2) * 128 + lane * 4 + (k & 3);
      const bool hit = (fmask >> k) & 1u;
      if constexpr (H == 64) {
        uint2 v = hit ? __ldg(reinterpret_cast<const uint2*>(bits) + e) : make_uint2(0u, 0u);
        blo[k] = v.x; bhi[k] = v.y;
      } else {
        blo[k] = hit ? __ldg(reinterpret_cast<const uint32_t*>(bits) + 2 * e) : 0u;
      }
    }
    int num0 = 0, num1 = 0;
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
      uint32_t bal = __ballot_sync(0xffffffffu, (fmask >> k) & 1u);
      while (bal) {
        const int src = __ffs(bal) - 1;
        num0 += int((__shfl_sync(0xffffffffu, blo[k], src) >> lane) & 1u);
        if constexpr (H == 64) num1 += int((__shfl_sync(0xffffffffu, bhi[k], src) >> lane) & 1u);
        bal &= (bal - 1u);
      }
    }
    const bool bg = (my_bad == 0) && (my_valid > 0) && (den > 0);
    if (lane == 0) s_bg = int(bg);
    const float inv_d = float(max(den, 1));
    s_rt[lane] = bg ? ptx_div_full(float(num0), inv_d) : NAN;
    if constexpr (H == 64) s_rt[32 + lane] = bg ? ptx_div_full(float(num1), inv_d) : NAN;
  }
  if (warp >= 1) asm volatile("cp.async.wait_group 0;" ::: "memory");
  __syncthreads();

  const bool bg = (s_bg != 0);
  if (t < H) {
    const float rt_val = s_rt[t];
    const float wv = weights[int64_t(row) * H + t];
    rates[int64_t(row) * H + t] = rt_val;
    s_wr[t] = __fmul_rn(wv, rt_val);
    if (!(fabsf(wv) < INFINITY && fabsf(rt_val) < INFINITY && rt_val >= 0.f && rt_val <= 1.f))
      atomicAnd(&s_hw_ok, 0);
  }
  __syncthreads();

  float wsum[4] = {0.f, 0.f, 0.f, 0.f};
  bool q_ok = true;
  #pragma unroll
  for (int w = 0; w < 4; ++w) {
    #pragma unroll
    for (int j = 0; j < H / 4; ++j) {
      const int h = w * (H / 4) + j;
      const uint8_t qb = s_q[h * 128 + t];
      q_ok &= ((qb & 0x7fu) != 0x7fu);
      __nv_fp8_e4m3 fq; *reinterpret_cast<uint8_t*>(&fq) = qb;
      wsum[w] = __fadd_rn(wsum[w], __fmul_rn(float(fq), s_wr[h]));
    }
  }
  const float vec = __fadd_rn(__fadd_rn(wsum[0], wsum[1]), __fadd_rn(wsum[2], wsum[3]));
  if (!(q_ok && fabsf(vec) < INFINITY)) atomicAnd(&s_hw_ok, 0);
  const float av = fabsf(vec);
  const uint32_t au = (av < INFINITY) ? __float_as_uint(av) : 0u;
  const float amax = __uint_as_float(__reduce_max_sync(0xffffffffu, au));
  if (lane == 0) s_max_vec[warp] = amax;
  __syncthreads();

  const float mx = fmaxf(fmaxf(s_max_vec[0], s_max_vec[1]), fmaxf(s_max_vec[2], s_max_vec[3]));
  const float sc = (mx > 0.f) ? ptx_div_full(mx, 448.0f) : 1.0f;
  const bool ag = bg && (s_hw_ok != 0) && (sc > 0.f) && (sc < INFINITY);
  __nv_fp8_e4m3 q_fp8(ag ? ptx_div_full(vec, sc) : 0.0f);
  const bool fg = __syncthreads_and(ag && (fabsf(float(q_fp8)) < INFINITY));
  fine[int64_t(row) * 128 + t] = fg ? *reinterpret_cast<uint8_t*>(&q_fp8) : 0u;
  if (t < 4) scale_out[int64_t(row) * 4 + t] = (t == 0) ? (fg ? sc : 1.0f) : 0.0f;
  if (t == 0) hint_out[row] = fg ? 2 : 0;
}

// Local focus+pack v2: cp.async Q -> s_q, hoisted weights, REDUX cut search, parallel 16-entry bits prefetch (lo32 for H=32).
template <int H>
__global__ __launch_bounds__(128, 8) void focus_pack_local_v2_kernel(
    const float* __restrict__ scores, const int64_t* __restrict__ bits, float* __restrict__ rates,
    const uint8_t* __restrict__ q_u8, const float* __restrict__ weights,
    uint8_t* __restrict__ fine, float* __restrict__ scale_out, int32_t* __restrict__ hint_out,
    const int32_t* __restrict__ ends, int32_t* __restrict__ ext_error) {
  __shared__ __align__(16) uint8_t s_q[H * 128];
  __shared__ float s_wr[4][H], s_max[4][4];
  __shared__ int s_base_ok[4], s_hw_ok[4], s_q_ok[4];

  const int pid = blockIdx.x, t = threadIdx.x, lane = t & 31, seg = t >> 5;
  const int row = (pid >> 1) * 4 + 2 + (pid & 1);
  {
    const uint8_t* qsrc = q_u8 + int64_t(row) * H * 128;
    for (int c = t; c < H * 8; c += 128) {
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                   :: "r"(smem_u32(s_q + c * 16)), "l"(qsrc + c * 16) : "memory");
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
  }
  const float w0 = weights[int64_t(row) * H + lane];
  const float w1 = (H == 64) ? weights[int64_t(row) * H + 32 + lane] : 0.f;
  if (t == 0) {
    int en = ends[row];
    if (en < 12288 || en > 1048576) atomicOr(ext_error, 512);
  }
  if (t < 4) { s_hw_ok[t] = 1; s_q_ok[t] = 1; }

  const int out_r = row * 4 + seg;
  const int64_t s_base = int64_t(row) * 2048 + seg * 512;
  float r[16];
  uint32_t key[16];
  uint32_t fin_m = 0u;
  int my_valid = 0, my_bad = 0;
  #pragma unroll
  for (int g = 0; g < 4; ++g) {
    float4 rv = reinterpret_cast<const float4*>(scores + s_base)[g * 32 + lane];
    float xs[4] = {rv.x, rv.y, rv.z, rv.w};
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int k = g * 4 + j;
      r[k] = xs[j];
      const bool fin = fabsf(xs[j]) < INFINITY;
      if (fin) fin_m |= (1u << k);
      key[k] = fin ? f32_ord(xs[j]) : 0u;
      my_valid += int(fin);
      my_bad += int(isnan(xs[j]) || (xs[j] == INFINITY));
    }
  }
  my_valid = __reduce_add_sync(0xffffffffu, my_valid);
  my_bad = __reduce_add_sync(0xffffffffu, my_bad);
  if (lane == 0 && my_bad) atomicOr(ext_error, 1);

  int rem = max(1, (my_valid * 2 + 99) / 100);
  uint32_t alive = fin_m;
  float cut = -INFINITY;
  #pragma unroll 1
  for (int it = 0; it < 11; ++it) {
    uint32_t m = 0u;
    #pragma unroll
    for (int k = 0; k < 16; ++k) m = max(m, ((alive >> k) & 1u) ? key[k] : 0u);
    m = __reduce_max_sync(0xffffffffu, m);
    if (m == 0u) break;
    int my_eq = 0;
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
      if (((alive >> k) & 1u) && key[k] == m) { alive &= ~(1u << k); ++my_eq; }
    }
    const int eq = __reduce_add_sync(0xffffffffu, my_eq);
    if (rem <= eq) { cut = ord_f32(m); break; }
    rem -= eq;
  }

  uint32_t fmask = 0u;
  #pragma unroll
  for (int k = 0; k < 16; ++k) if (((fin_m >> k) & 1u) && r[k] >= cut) fmask |= (1u << k);
  const int den = __reduce_add_sync(0xffffffffu, __popc(fmask));

  uint32_t blo[16], bhi[(H == 64) ? 16 : 1];
  #pragma unroll
  for (int k = 0; k < 16; ++k) {
    const int64_t e = s_base + (k >> 2) * 128 + lane * 4 + (k & 3);
    const bool hit = (fmask >> k) & 1u;
    if constexpr (H == 64) {
      uint2 v = hit ? __ldg(reinterpret_cast<const uint2*>(bits) + e) : make_uint2(0u, 0u);
      blo[k] = v.x; bhi[k] = v.y;
    } else {
      blo[k] = hit ? __ldg(reinterpret_cast<const uint32_t*>(bits) + 2 * e) : 0u;
    }
  }
  int num0 = 0, num1 = 0;
  #pragma unroll
  for (int k = 0; k < 16; ++k) {
    uint32_t bal = __ballot_sync(0xffffffffu, (fmask >> k) & 1u);
    while (bal) {
      const int src = __ffs(bal) - 1;
      num0 += int((__shfl_sync(0xffffffffu, blo[k], src) >> lane) & 1u);
      if constexpr (H == 64) num1 += int((__shfl_sync(0xffffffffu, bhi[k], src) >> lane) & 1u);
      bal &= (bal - 1u);
    }
  }
  const bool bg = (my_bad == 0) && (my_valid > 0) && (den > 0);
  if (lane == 0) s_base_ok[seg] = int(bg);
  const float inv_d = float(max(den, 1));
  const float rt0 = bg ? ptx_div_full(float(num0), inv_d) : NAN;
  rates[int64_t(out_r) * H + lane] = rt0;
  s_wr[seg][lane] = __fmul_rn(w0, rt0);
  bool ok_h = (fabsf(w0) < INFINITY) && (fabsf(rt0) < INFINITY) && (rt0 >= 0.f) && (rt0 <= 1.f);
  if constexpr (H == 64) {
    const float rt1 = bg ? ptx_div_full(float(num1), inv_d) : NAN;
    rates[int64_t(out_r) * H + 32 + lane] = rt1;
    s_wr[seg][32 + lane] = __fmul_rn(w1, rt1);
    ok_h &= (fabsf(w1) < INFINITY) && (fabsf(rt1) < INFINITY) && (rt1 >= 0.f) && (rt1 <= 1.f);
  }
  if (__ballot_sync(0xffffffffu, !ok_h) && lane == 0) s_hw_ok[seg] = 0;
  asm volatile("cp.async.wait_group 0;" ::: "memory");
  __syncthreads();

  float wsum[4][4] = {{0.f}};
  bool q_ok = true;
  #pragma unroll
  for (int w = 0; w < 4; ++w) {
    #pragma unroll
    for (int j = 0; j < H / 4; ++j) {
      const int h = w * (H / 4) + j;
      const uint8_t qb = s_q[h * 128 + t];
      q_ok &= ((qb & 0x7fu) != 0x7fu);
      __nv_fp8_e4m3 fq; *reinterpret_cast<uint8_t*>(&fq) = qb;
      const float qf = float(fq);
      #pragma unroll
      for (int s = 0; s < 4; ++s) wsum[s][w] = __fadd_rn(wsum[s][w], __fmul_rn(qf, s_wr[s][h]));
    }
  }
  float vec[4];
  #pragma unroll
  for (int s = 0; s < 4; ++s) {
    vec[s] = __fadd_rn(__fadd_rn(wsum[s][0], wsum[s][1]), __fadd_rn(wsum[s][2], wsum[s][3]));
    if (!(q_ok && fabsf(vec[s]) < INFINITY)) atomicAnd(&s_hw_ok[s], 0);
    const float av = fabsf(vec[s]);
    const uint32_t au = (av < INFINITY) ? __float_as_uint(av) : 0u;
    const float amax = __uint_as_float(__reduce_max_sync(0xffffffffu, au));
    if (lane == 0) s_max[s][seg] = amax;
  }
  __syncthreads();

  uint8_t q_bytes[4];
  float sc_arr[4];
  #pragma unroll
  for (int s = 0; s < 4; ++s) {
    const float mx = fmaxf(fmaxf(s_max[s][0], s_max[s][1]), fmaxf(s_max[s][2], s_max[s][3]));
    const float sc = (mx > 0.f) ? ptx_div_full(mx, 448.0f) : 1.0f;
    sc_arr[s] = sc;
    const bool ag = (s_base_ok[s] != 0) && (s_hw_ok[s] != 0) && (sc > 0.f) && (sc < INFINITY);
    __nv_fp8_e4m3 q_fp8(ag ? ptx_div_full(vec[s], sc) : 0.0f);
    if (!(fabsf(float(q_fp8)) < INFINITY)) atomicAnd(&s_q_ok[s], 0);
    q_bytes[s] = *reinterpret_cast<uint8_t*>(&q_fp8);
  }
  __syncthreads();

  #pragma unroll
  for (int s = 0; s < 4; ++s) {
    const int out_row = row * 4 + s;
    const float sc = sc_arr[s];
    const bool fg = (s_base_ok[s] != 0) && (s_hw_ok[s] != 0) && (s_q_ok[s] != 0) && (sc > 0.f) && (sc < INFINITY);
    fine[int64_t(out_row) * 128 + t] = fg ? q_bytes[s] : 0u;
    if (t < 4) scale_out[int64_t(out_row) * 4 + t] = (t == 0) ? (fg ? sc : 1.0f) : 0.0f;
    if (t == 0) hint_out[out_row] = fg ? 2 : 0;
  }
}

inline void launch_focus_pack_v2(
    torch::Tensor scores, torch::Tensor bits, torch::Tensor rates, torch::Tensor q_u8, torch::Tensor weights,
    torch::Tensor fine, torch::Tensor scale_out, torch::Tensor hint_out, torch::Tensor ends,
    torch::Tensor ext_error, int64_t rows, int64_t heads, bool is_local) {
  c10::cuda::CUDAGuard guard(scores.device());
  auto stream = at::cuda::getCurrentCUDAStream();
  bool check_ends = is_local || (heads == 64);
  int blocks = int(rows / 2);
  if (heads == 64) {
    if (is_local)
      focus_pack_local_v2_kernel<64><<<blocks, 128, 0, stream>>>(
          scores.data_ptr<float>(), bits.data_ptr<int64_t>(), rates.data_ptr<float>(),
          q_u8.data_ptr<uint8_t>(), weights.data_ptr<float>(), fine.data_ptr<uint8_t>(),
          scale_out.data_ptr<float>(), hint_out.data_ptr<int32_t>(), ends.data_ptr<int32_t>(),
          ext_error.data_ptr<int32_t>());
    else
      focus_pack_global_v2_kernel<64><<<blocks, 128, 0, stream>>>(
          scores.data_ptr<float>(), bits.data_ptr<int64_t>(), rates.data_ptr<float>(),
          q_u8.data_ptr<uint8_t>(), weights.data_ptr<float>(), fine.data_ptr<uint8_t>(),
          scale_out.data_ptr<float>(), hint_out.data_ptr<int32_t>(), ends.data_ptr<int32_t>(),
          ext_error.data_ptr<int32_t>(), check_ends);
  } else {
    if (is_local)
      focus_pack_local_v2_kernel<32><<<blocks, 128, 0, stream>>>(
          scores.data_ptr<float>(), bits.data_ptr<int64_t>(), rates.data_ptr<float>(),
          q_u8.data_ptr<uint8_t>(), weights.data_ptr<float>(), fine.data_ptr<uint8_t>(),
          scale_out.data_ptr<float>(), hint_out.data_ptr<int32_t>(), ends.data_ptr<int32_t>(),
          ext_error.data_ptr<int32_t>());
    else
      focus_pack_global_v2_kernel<32><<<blocks, 128, 0, stream>>>(
          scores.data_ptr<float>(), bits.data_ptr<int64_t>(), rates.data_ptr<float>(),
          q_u8.data_ptr<uint8_t>(), weights.data_ptr<float>(), fine.data_ptr<uint8_t>(),
          scale_out.data_ptr<float>(), hint_out.data_ptr<int32_t>(), ends.data_ptr<int32_t>(),
          ext_error.data_ptr<int32_t>(), check_ends);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace uni_v3_focus
