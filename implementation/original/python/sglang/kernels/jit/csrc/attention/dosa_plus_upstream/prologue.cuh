#pragma once
// Active SM100 prologue / key-health / error-merge kernels for DoSA++.
//
// Contents (exactly the active set used by the v8_fair stage order):
//   reset_order_gather_v2  - stable 4-way query tag + order + uint4 gather
//                            (from cuda_active/uni_v3_up_ext.cu)
//   inv_and_key_health     - inverse scatter + FP8/scale health + max |scale|
//                            (kernel from cuda_active/agy_rank_pack_sm100.cuh,
//                             launcher from cuda_active/agy_short_sm100.cu)
//   merge_seed_error       - deterministic seed/consumer error join
//                            (from cuda_active/agy_short_sm100.cu)
//
// clear_live_table_v2 already lives in rank_pack_v2.cuh (uni_v3_rank_pack) and is
// not duplicated here.
//
// The kernels are copied verbatim; only the enclosing namespace is renamed so the
// header can coexist with the other upstream headers in one translation unit.
// In particular agy_rank_pack::ptx_div_full is NOT reproduced: uni_v3_ptx already
// provides an identical device helper, and a second definition would be ambiguous
// under `using namespace`. None of the active kernels below use it.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

namespace dosa_prologue {

// ---------------------------------------------------------------------------
// reset_order_gather_v2 (verbatim from uni_v3_up_ext.cu, namespace renamed)
// ---------------------------------------------------------------------------

template <int H>
__global__ void reset_and_tags_v2_kernel(
    const float* __restrict__ input_w, int32_t* __restrict__ tags, int32_t* __restrict__ group_counts,
    int32_t* __restrict__ pool_head, int32_t* __restrict__ pool_status,
    int32_t* __restrict__ solo_n, int32_t* __restrict__ common_n,
    int32_t* __restrict__ solo_counts, int32_t* __restrict__ common_counts,
    int32_t* __restrict__ error, int32_t* __restrict__ seed_err, int32_t* __restrict__ replay_work,
    int rows, int solo_len, int common_len, int replay_len) {
  const int blk = blockIdx.x, t = threadIdx.x, row = blk * 128 + t;
  if (blk == 0 && t == 0) { *pool_head = 0; *pool_status = 0; *solo_n = 0; *common_n = 0; }
  int tag = -1;
  if (row < rows) {
    if (row < solo_len) solo_counts[row] = 0;
    if (row < common_len) common_counts[row] = 0;
    error[row] = 0; seed_err[row] = 0;
    if (row < replay_len) replay_work[row] = 0;
    const float* w_row = input_w + int64_t(row) * H;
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
    const int64_t* __restrict__ order, const uint4* __restrict__ in_q, const float* __restrict__ in_w,
    const int32_t* __restrict__ in_starts, const int32_t* __restrict__ in_ends,
    uint4* __restrict__ out_q, float* __restrict__ out_w, int32_t* __restrict__ out_starts, int32_t* __restrict__ out_ends) {
  const int dst = blockIdx.x, t = threadIdx.x;
  const int64_t src = order[dst];
  constexpr int QVecs = H * 8;
  const uint4* sq = in_q + src * QVecs;
  uint4* dq = out_q + int64_t(dst) * QVecs;
  #pragma unroll
  for (int i = t; i < QVecs; i += 256) dq[i] = sq[i];
  if (t < H) out_w[int64_t(dst) * H + t] = in_w[src * H + t];
  if (t == 0) { out_starts[dst] = in_starts[src]; out_ends[dst] = in_ends[src]; }
}

inline void launch_reset_order_gather_v2(
    torch::Tensor input_q, torch::Tensor input_w, torch::Tensor input_starts, torch::Tensor input_ends,
    torch::Tensor q, torch::Tensor w, torch::Tensor starts, torch::Tensor ends,
    torch::Tensor order, torch::Tensor tags, torch::Tensor group_counts,
    torch::Tensor pool_head, torch::Tensor pool_status, torch::Tensor solo_n, torch::Tensor common_n,
    torch::Tensor solo_counts, torch::Tensor common_counts,
    torch::Tensor error, torch::Tensor seed_err, torch::Tensor replay_work) {
  c10::cuda::CUDAGuard guard(input_q.device());
  const int rows = input_w.size(0), heads = input_w.size(1), groups = (rows + 127) / 128;
  auto stream = at::cuda::getCurrentCUDAStream();
  TORCH_CHECK(heads == 32 || heads == 64, "Expected H=32 or H=64");
  TORCH_CHECK((reinterpret_cast<uintptr_t>(group_counts.data_ptr()) & 15u) == 0u, "group_counts int4 align");
  if (heads == 32) {
    reset_and_tags_v2_kernel<32><<<groups, 128, 0, stream>>>(
        input_w.data_ptr<float>(), tags.data_ptr<int32_t>(), group_counts.data_ptr<int32_t>(),
        pool_head.data_ptr<int32_t>(), pool_status.data_ptr<int32_t>(), solo_n.data_ptr<int32_t>(),
        common_n.data_ptr<int32_t>(), solo_counts.data_ptr<int32_t>(), common_counts.data_ptr<int32_t>(),
        error.data_ptr<int32_t>(), seed_err.data_ptr<int32_t>(), replay_work.data_ptr<int32_t>(),
        rows, solo_counts.numel(), common_counts.numel(), replay_work.numel());
    compute_order_v2_kernel<<<groups, 128, 0, stream>>>(
        tags.data_ptr<int32_t>(), group_counts.data_ptr<int32_t>(), order.data_ptr<int64_t>(), rows, groups);
    gather_ordered_inputs_v2_kernel<32><<<rows, 256, 0, stream>>>(
        order.data_ptr<int64_t>(), reinterpret_cast<const uint4*>(input_q.data_ptr()), input_w.data_ptr<float>(),
        input_starts.data_ptr<int32_t>(), input_ends.data_ptr<int32_t>(), reinterpret_cast<uint4*>(q.data_ptr()),
        w.data_ptr<float>(), starts.data_ptr<int32_t>(), ends.data_ptr<int32_t>());
  } else {
    reset_and_tags_v2_kernel<64><<<groups, 128, 0, stream>>>(
        input_w.data_ptr<float>(), tags.data_ptr<int32_t>(), group_counts.data_ptr<int32_t>(),
        pool_head.data_ptr<int32_t>(), pool_status.data_ptr<int32_t>(), solo_n.data_ptr<int32_t>(),
        common_n.data_ptr<int32_t>(), solo_counts.data_ptr<int32_t>(), common_counts.data_ptr<int32_t>(),
        error.data_ptr<int32_t>(), seed_err.data_ptr<int32_t>(), replay_work.data_ptr<int32_t>(),
        rows, solo_counts.numel(), common_counts.numel(), replay_work.numel());
    compute_order_v2_kernel<<<groups, 128, 0, stream>>>(
        tags.data_ptr<int32_t>(), group_counts.data_ptr<int32_t>(), order.data_ptr<int64_t>(), rows, groups);
    gather_ordered_inputs_v2_kernel<64><<<rows, 256, 0, stream>>>(
        order.data_ptr<int64_t>(), reinterpret_cast<const uint4*>(input_q.data_ptr()), input_w.data_ptr<float>(),
        input_starts.data_ptr<int32_t>(), input_ends.data_ptr<int32_t>(), reinterpret_cast<uint4*>(q.data_ptr()),
        w.data_ptr<float>(), starts.data_ptr<int32_t>(), ends.data_ptr<int32_t>());
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// ---------------------------------------------------------------------------
// inv_and_key_health (kernel verbatim from agy_rank_pack_sm100.cuh,
// launcher verbatim from agy_short_sm100.cu)
// ---------------------------------------------------------------------------

// Fuses inverse.scatter_(0, permutation, arange(nk)) + fields.key_health
__global__ __launch_bounds__(128, 8) void inv_and_key_health_sm100_kernel(
    const int64_t* __restrict__ perm, int64_t* __restrict__ inv,
    const uint32_t* __restrict__ k_u32, const float* __restrict__ scale,
    const int32_t* __restrict__ live_nk, int32_t* __restrict__ gain_i32, int capacity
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
    torch::Tensor live_nk, torch::Tensor gain, int64_t cap) {
  c10::cuda::CUDAGuard guard(perm.device());
  int blocks = int((cap + 127) / 128);
  inv_and_key_health_sm100_kernel<<<blocks, 128, 0, at::cuda::getCurrentCUDAStream()>>>(
      perm.data_ptr<int64_t>(), inv.data_ptr<int64_t>(),
      reinterpret_cast<const uint32_t*>(k_u8.data_ptr()), scale.data_ptr<float>(),
      live_nk.data_ptr<int32_t>(), reinterpret_cast<int32_t*>(gain.data_ptr()), int(cap));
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
