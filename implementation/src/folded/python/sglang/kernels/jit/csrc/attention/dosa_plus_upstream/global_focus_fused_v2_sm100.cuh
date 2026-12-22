// global_focus_fused_v2_sm100.cuh -- v2 persistent fused global_sample (v3 numerics) + focus_pack_global_v2
// 1 CTA/SM, 14 warps (448 thr), batches of 4 global queries -> tcgen05 N = 4H (128 / 256), TMEM 512 cols.
//   w0     : producer (512 sampled K rows once, then Q/W/start/end for 4 queries per batch, 3 stages)
//   w1     : TMEM alloc + MMA (H=32: 4 x 128-col acc buffers, H=64: 2 x 256)
//   w2..w9 : two epilogue groups for alternating K tiles
//   w10..13 : focus: warp f runs the cut of query f (4 in parallel), then all 128 threads finish 4 queries.
// Score/bits are double buffered, so focus(batch j) overlaps epilogue(batch j+1).
#pragma once
#include "local_focus_fused_v2_sm100.cuh"

namespace uni_v5_sm100 {

constexpr int GF2_SAMPLES = 512, GF2_QB = 4, GF2_NQ = 3, GF2_EPILOGUES = 2, GF2_FOCUS = 2 + GF2_EPILOGUES * 4, GF2_THREADS = 32 * (GF2_FOCUS + 4);
template <int H> __host__ __device__ constexpr int gf2_nacc() { return (H == 32) ? 4 : 2; }
// Release the accumulator after the last query fragment.
constexpr int GF2_QUERIES_PER_PASS = 1;

template <int H> struct __align__(1024) GlobalSmem2 {
  uint8_t k[4][128 * 128];                     // resident sample-K tiles (SW128 K-major)
  uint8_t q[GF2_NQ][GF2_QB * H * 128];         // 4 queries x H rows, SW128 K-major (N = 4H)
  alignas(16) float score[2][GF2_QB][GF2_SAMPLES];
  alignas(16) bits_t<H> bits[2][GF2_QB][GF2_SAMPLES];
  int32_t key[GF2_SAMPLES];                    // -1 => !inb
  float ks[GF2_SAMPLES];
  alignas(16) float w[GF2_NQ][GF2_QB][H];
  int32_t se[GF2_NQ][GF2_QB][2];
  alignas(16) float f_wr[2][GF2_QB][H];
  float f_max[2][GF2_QB][4];
  int f_bg[2][GF2_QB], f_hw[2][GF2_QB], f_vok[2][GF2_QB][4], f_qok[2][GF2_QB][4];
  uint64_t k_full, meta_full, q_full[GF2_NQ], q_empty[GF2_NQ], acc_full[gf2_nacc<H>()], acc_empty[gf2_nacc<H>()],
      sc_full[2], sc_empty[2];
  uint32_t tmem_base;
};
static_assert(sizeof(GlobalSmem2<32>) + 1024 <= 232448, "GlobalSmem2<32> too large");
static_assert(sizeof(GlobalSmem2<64>) + 1024 <= 232448, "GlobalSmem2<64> too large");

__device__ __forceinline__ int gf2_row(int g) { return (g >> 1) * 4 + (g & 1); }

template <int H, bool kCpK>
__global__ void __launch_bounds__(GF2_THREADS, 1) global_focus_fused_v2_kernel(
    const __grid_constant__ CUtensorMap tmap_k, const uint8_t* __restrict__ q_u8, const float* __restrict__ wts,
    const uint8_t* __restrict__ k_u8, const float* __restrict__ kscale, const int32_t* __restrict__ starts,
    const int32_t* __restrict__ ends, const int32_t* __restrict__ live_ptr, const int64_t* __restrict__ sample_ids,
    const int capacity, const int n_global, float* __restrict__ rates, uint8_t* __restrict__ fine,
    float* __restrict__ scale_out, int32_t* __restrict__ hint_out, int32_t* __restrict__ ext_error,
    const int check_ends, float* __restrict__ dbg_scores, int64_t* __restrict__ dbg_bits) {
  constexpr int NACC = gf2_nacc<H>(), QP = GF2_QUERIES_PER_PASS, NPASS = GF2_QB / QP, NQC = GF2_QB * H;
  constexpr uint32_t COLS = uint32_t(NACC * NQC);
  constexpr uint32_t IDESC = idesc_e4m3_m128<NQC>();
  static_assert(COLS == 512u, "TMEM columns");
  static_assert(NACC % GF2_EPILOGUES == 0, "Each accumulator has a single consumer group");
  GlobalSmem2<H>& s = *reinterpret_cast<GlobalSmem2<H>*>(dyn_smem_1024());
  const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
  const int nb = (n_global + GF2_QB - 1) / GF2_QB;

  if (t == 0) {
    mbar_init(&s.k_full, 1);
    mbar_init(&s.meta_full, 1);
#pragma unroll
    for (int i = 0; i < GF2_NQ; ++i) { mbar_init(&s.q_full[i], 1); mbar_init(&s.q_empty[i], 4); }
#pragma unroll
    for (int i = 0; i < NACC; ++i) { mbar_init(&s.acc_full[i], 1); mbar_init(&s.acc_empty[i], 4); }
#pragma unroll
    for (int i = 0; i < 2; ++i) { mbar_init(&s.sc_full[i], 4 * GF2_EPILOGUES); mbar_init(&s.sc_empty[i], 4); }
    mbar_fence_init();
    if constexpr (!kCpK) prefetch_tmap(&tmap_k);
  }
  if (warp == 1) { tmem_alloc(&s.tmem_base, COLS); tmem_relinquish(); }
  tc_fence_before();
  __syncthreads();
  tc_fence_after();
  const uint32_t tbase = s.tmem_base;
  pdl_trigger();
  pdl_wait();

  if (warp == 0) {  // ---------------- producer ----------------
    const int live = __ldg(live_ptr);
    int crd[4][4];
#pragma unroll
    for (int tile = 0; tile < 4; ++tile) {
#pragma unroll
      for (int jj = 0; jj < 4; ++jj) {
        const int i = tile * 128 + lane * 4 + jj;
        const int key = int(int32_t(__ldg(reinterpret_cast<const long long*>(sample_ids) + i)));
        const bool inb = (key >= 0) && (key < live) && (key < capacity);
        s.key[i] = inb ? key : -1;
        s.ks[i] = inb ? __ldg(kscale + key) : 0.0f;
        crd[tile][jj] = inb ? key : 0;
      }
    }
    __syncwarp();
    if (lane == 0) mbar_arrive(&s.meta_full);
    if constexpr (!kCpK) {
      if (lane == 0) mbar_expect_tx(&s.k_full, 4u * 128u * 128u);
      __syncwarp();
#pragma unroll
      for (int tile = 0; tile < 4; ++tile)
        tma_gather4(s.k[tile] + lane * 512, &tmap_k, crd[tile][0], crd[tile][1], crd[tile][2], crd[tile][3],
                    &s.k_full);
    } else {
#pragma unroll
      for (int tile = 0; tile < 4; ++tile)
#pragma unroll
        for (int jj = 0; jj < 4; ++jj)
#pragma unroll
          for (int ch = 0; ch < 8; ++ch)
            cp_async16(s.k[tile] + sw128(uint32_t(lane * 4 + jj), uint32_t(ch * 16)),
                       k_u8 + int64_t(crd[tile][jj]) * 128 + ch * 16);
      cp_async_commit();
      cp_async_wait_all();
      fence_proxy_async();
      __syncwarp();
      if (lane == 0) mbar_arrive(&s.k_full);
    }
    int jb = 0;
    for (int b = int(blockIdx.x); b < nb; b += int(gridDim.x), ++jb) {
      const int qs = jb % GF2_NQ;
      mbar_wait_parity(&s.q_empty[qs], uint32_t(((jb / GF2_NQ) & 1) ^ 1));
#pragma unroll 4
      for (int c = lane; c < GF2_QB * H * 8; c += 32) {
        const int qi = c / (H * 8), cc = c % (H * 8);
        const int g = b * GF2_QB + qi;
        if (g < n_global)
          cp_async16(s.q[qs] + sw128(uint32_t(qi * H + (cc >> 3)), uint32_t((cc & 7) * 16)),
                     q_u8 + int64_t(gf2_row(g)) * H * 128 + cc * 16);
      }
      cp_async_commit();
      for (int i = lane; i < GF2_QB * H; i += 32) {
        const int qi = i / H, h = i % H;
        const int g = b * GF2_QB + qi;
        float wv = 0.0f;
        if (g < n_global) wv = __ldg(wts + int64_t(gf2_row(g)) * H + h);
        s.w[qs][qi][h] = wv;
      }
      if (lane < GF2_QB) {
        const int g = b * GF2_QB + lane;
        int sv = 0, ev = 0;
        if (g < n_global) { sv = __ldg(starts + gf2_row(g)); ev = __ldg(ends + gf2_row(g)); }
        s.se[qs][lane][0] = sv;
        s.se[qs][lane][1] = ev;
      }
      cp_async_wait_all();
      fence_proxy_async();
      __syncwarp();
      if (lane == 0) mbar_arrive(&s.q_full[qs]);
    }
  } else if (warp == 1) {  // ---------------- MMA issuer ----------------
    if (lane == 0) {
      mbar_wait_parity(&s.k_full, 0);
      tc_fence_after();
      int jb = 0;
      uint32_t tl = 0u;
      for (int b = int(blockIdx.x); b < nb; b += int(gridDim.x), ++jb) {
        const int qs = jb % GF2_NQ;
        mbar_wait_parity(&s.q_full[qs], uint32_t((jb / GF2_NQ) & 1));
        tc_fence_after();
        const uint64_t bd = sdesc_sw128(smem_u32(s.q[qs]));
#pragma unroll 1
        for (int tile = 0; tile < 4; ++tile, ++tl) {
          const uint32_t ab = tl % uint32_t(NACC);
          mbar_wait_parity(&s.acc_empty[ab], ((tl / uint32_t(NACC)) & 1u) ^ 1u);
          tc_fence_after();
          const uint64_t ad = sdesc_sw128(smem_u32(s.k[tile]));
          const uint32_t d = tbase + ab * uint32_t(NQC);
#pragma unroll
          for (int kk = 0; kk < 4; ++kk) umma_f8(d, ad + 2u * kk, bd + 2u * kk, IDESC, uint32_t(kk));
          umma_commit(&s.acc_full[ab]);
        }
      }
    }
    __syncwarp();
  } else if (warp < GF2_FOCUS) {  // ---------------- epilogue (warps 2..9) ----------------
    const int qq = warp & 3;
    mbar_wait_parity(&s.meta_full, 0);
    int jb = 0;
    // Each group reads all four lane bands of its own K tile.
    const int group = (warp - 2) / 4;
    uint32_t tl = group;
    for (int b = int(blockIdx.x); b < nb; b += int(gridDim.x), ++jb) {
      const int qs = jb % GF2_NQ, sb = jb & 1;
      mbar_wait_parity(&s.q_full[qs], uint32_t((jb / GF2_NQ) & 1));
      mbar_wait_parity(&s.sc_empty[sb], uint32_t(((jb >> 1) & 1) ^ 1));
      int stq[GF2_QB], enq[GF2_QB];
#pragma unroll
      for (int qi = 0; qi < GF2_QB; ++qi) { stq[qi] = s.se[qs][qi][0]; enq[qi] = s.se[qs][qi][1]; }
#pragma unroll 1
      for (int tile = group; tile < 4; tile += GF2_EPILOGUES, tl += GF2_EPILOGUES) {
        const uint32_t ab = tl % uint32_t(NACC);
        mbar_wait_parity(&s.acc_full[ab], (tl / uint32_t(NACC)) & 1u);
        tc_fence_after();
        const int si = tile * 128 + qq * 32 + lane;
        const int key = s.key[si];
        const float ksv = s.ks[si];
#pragma unroll
        for (int pass = 0; pass < NPASS; ++pass) {
          uint32_t r[QP * H];
          const uint32_t ta = tbase + (uint32_t(qq * 32) << 16) + ab * uint32_t(NQC) + uint32_t(pass * QP * H);
#pragma unroll
          for (int c = 0; c < QP * H / 32; ++c) tmem_ld_x32(ta + uint32_t(c * 32), r + c * 32);
          tmem_wait_ld();
          if (pass == NPASS - 1) {
            tc_fence_before();
            __syncwarp();
            if (lane == 0) mbar_arrive(&s.acc_empty[ab]);
          }
          float scv[QP];
          bits_t<H> btv[QP];
          bool afv[QP];
          key_epilogue_multi<H, QP>(r, ksv, &s.w[qs][pass * QP][0], scv, btv, afv);
#pragma unroll
          for (int u = 0; u < QP; ++u) {
            const int qi = pass * QP + u;
            const bool vis = (key >= 0) && ((key < 12288) || ((key >= stq[qi]) && (key < enq[qi])));
            const bool good = afv[u] && (fabsf(scv[u]) < INFINITY);
            const float so = vis ? (good ? scv[u] : __uint_as_float(kCanonNaN)) : -INFINITY;
            const bits_t<H> bo = (vis && good) ? btv[u] : bits_t<H>(0);
            s.score[sb][qi][si] = so;
            s.bits[sb][qi][si] = bo;
            if (dbg_scores != nullptr || dbg_bits != nullptr) {
              const int g = b * GF2_QB + qi;
              if (g < n_global) {
                const int row = gf2_row(g);
                if (dbg_scores) dbg_scores[int64_t(row) * GF2_SAMPLES + si] = so;
                if (dbg_bits) dbg_bits[int64_t(row) * GF2_SAMPLES + si] = int64_t(uint64_t(bo));
              }
            }
          }
        }
      }
      __syncwarp();
      if (lane == 0) mbar_arrive(&s.sc_full[sb]);
    }
  } else {  // ---------------- focus (warps 10..13) ----------------
    const int fw = warp - GF2_FOCUS;
    const int tt = fw * 32 + lane;  // feature dim 0..127
    int jb = 0;
    for (int b = int(blockIdx.x); b < nb; b += int(gridDim.x), ++jb) {
      const int qs = jb % GF2_NQ, sb = jb & 1;
      mbar_wait_parity(&s.sc_full[sb], uint32_t((jb >> 1) & 1));
      mbar_wait_parity(&s.q_full[qs], uint32_t((jb / GF2_NQ) & 1));
      {  // phase 1: warp fw owns query fw (cut + rates + unused-row zeros)
        const int g = b * GF2_QB + fw;
        const bool valid = g < n_global;
        const int row = gf2_row(g), unused = row + 2;
        int my_valid = 0, my_bad = 0, den = 0, num0 = 0, num1 = 0;
        if (valid) focus_cut_warp_v2<H>(s.score[sb][fw], s.bits[sb][fw], lane, my_valid, my_bad, den, num0, num1);
        __syncwarp();
        if (lane == 0) mbar_arrive(&s.sc_empty[sb]);
        const bool bg0 = valid && (my_bad == 0) && (my_valid > 0) && (den > 0);
        const float inv_d = float(max(den, 1));
        const float rt0 = bg0 ? ptx_div_full(float(num0), inv_d) : NAN;
        const float w0 = s.w[qs][fw][lane];
        s.f_wr[sb][fw][lane] = __fmul_rn(w0, rt0);
        bool ok = (fabsf(w0) < INFINITY) && (fabsf(rt0) < INFINITY) && (rt0 >= 0.f) && (rt0 <= 1.f);
        float rt1 = 0.f;
        if constexpr (H == 64) {
          rt1 = bg0 ? ptx_div_full(float(num1), inv_d) : NAN;
          const float w1 = s.w[qs][fw][32 + lane];
          s.f_wr[sb][fw][32 + lane] = __fmul_rn(w1, rt1);
          ok = ok && (fabsf(w1) < INFINITY) && (fabsf(rt1) < INFINITY) && (rt1 >= 0.f) && (rt1 <= 1.f);
        }
        const uint32_t badm = __ballot_sync(kFull, !ok);
        if (valid) {
          rates[int64_t(row) * H + lane] = rt0;
          rates[int64_t(unused) * H + lane] = 0.0f;
          if constexpr (H == 64) {
            rates[int64_t(row) * H + 32 + lane] = rt1;
            rates[int64_t(unused) * H + 32 + lane] = 0.0f;
          }
#pragma unroll
          for (int i = lane; i < 128; i += 32) fine[int64_t(unused) * 128 + i] = 0u;
          if (lane < 4) scale_out[int64_t(unused) * 4 + lane] = 1.0f;
          if (lane == 0) {
            hint_out[unused] = 0;
            if (check_ends) {
              const int en = s.se[qs][fw][1];  // == ends[row]
              if (en < 12288 || en > 1048576) atomicOr(ext_error, 512);
            }
          }
        }
        if (lane == 0) { s.f_bg[sb][fw] = int(bg0); s.f_hw[sb][fw] = int(badm == 0u); }
      }
      bar_named128<1>();

      // phase 2: vec for 4 queries (v1 chain order; q_ok implied by NaN propagation into vec)
      float vec[GF2_QB];
#pragma unroll
      for (int qi = 0; qi < GF2_QB; ++qi) {
        const uint8_t* qb = s.q[qs] + qi * H * 128;
        const float* wr = s.f_wr[sb][qi];
        float wsum[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int w = 0; w < 4; ++w) {
#pragma unroll
          for (int j4 = 0; j4 < H / 16; ++j4) {
            const float4 wr4 = reinterpret_cast<const float4*>(wr + w * (H / 4))[j4];
#pragma unroll
            for (int jj = 0; jj < 4; ++jj) {
              const int h = w * (H / 4) + j4 * 4 + jj;
              const float wv = (jj == 0) ? wr4.x : (jj == 1) ? wr4.y : (jj == 2) ? wr4.z : wr4.w;
              const uint8_t qv = qb[sw128(uint32_t(h), uint32_t(tt))];
              __nv_fp8_e4m3 fq; *reinterpret_cast<uint8_t*>(&fq) = qv;
              wsum[w] = __fadd_rn(wsum[w], __fmul_rn(float(fq), wv));
            }
          }
        }
        vec[qi] = __fadd_rn(__fadd_rn(wsum[0], wsum[1]), __fadd_rn(wsum[2], wsum[3]));
        const float av = fabsf(vec[qi]);
        const bool vok = av < INFINITY;
        const uint32_t au = vok ? __float_as_uint(av) : 0u;
        const uint32_t am = __reduce_max_sync(kFull, au);
        const uint32_t vb = __ballot_sync(kFull, !vok);
        if (lane == 0) { s.f_max[sb][qi][fw] = __uint_as_float(am); s.f_vok[sb][qi][fw] = int(vb == 0u); }
      }
      bar_named128<1>();

      // phase 3: scale + fp8 quantization
      uint8_t qbv[GF2_QB];
      float scv[GF2_QB];
      bool agv[GF2_QB];
#pragma unroll
      for (int qi = 0; qi < GF2_QB; ++qi) {
        const float mx = fmaxf(fmaxf(s.f_max[sb][qi][0], s.f_max[sb][qi][1]),
                               fmaxf(s.f_max[sb][qi][2], s.f_max[sb][qi][3]));
        const float sc = (mx > 0.f) ? ptx_div_full(mx, 448.0f) : 1.0f;
        const bool hw = (s.f_hw[sb][qi] != 0) && (s.f_vok[sb][qi][0] != 0) && (s.f_vok[sb][qi][1] != 0) &&
                        (s.f_vok[sb][qi][2] != 0) && (s.f_vok[sb][qi][3] != 0);
        const bool ag = (s.f_bg[sb][qi] != 0) && hw && (sc > 0.f) && (sc < INFINITY);
        __nv_fp8_e4m3 q_fp8(ag ? ptx_div_full(vec[qi], sc) : 0.0f);
        const bool okq = ag && (fabsf(float(q_fp8)) < INFINITY);
        const uint32_t qm = __ballot_sync(kFull, !okq);
        if (lane == 0) s.f_qok[sb][qi][fw] = int(qm == 0u);
        qbv[qi] = *reinterpret_cast<uint8_t*>(&q_fp8);
        scv[qi] = sc;
        agv[qi] = ag;
      }
      bar_named128<1>();

      // phase 4: outputs (fg == AND over 128 threads of (ag && finite), as v1 bar.red.and)
#pragma unroll
      for (int qi = 0; qi < GF2_QB; ++qi) {
        const int g = b * GF2_QB + qi;
        if (g < n_global) {
          const int row = gf2_row(g);
          const bool fg = agv[qi] && (s.f_qok[sb][qi][0] != 0) && (s.f_qok[sb][qi][1] != 0) &&
                          (s.f_qok[sb][qi][2] != 0) && (s.f_qok[sb][qi][3] != 0);
          fine[int64_t(row) * 128 + tt] = fg ? qbv[qi] : 0u;
          if (tt < 4) scale_out[int64_t(row) * 4 + tt] = (tt == 0) ? (fg ? scv[qi] : 1.0f) : 0.0f;
          if (tt == 0) hint_out[row] = fg ? 2 : 0;
        }
      }
      __syncwarp();
      if (lane == 0) mbar_arrive(&s.q_empty[qs]);
    }
  }
  tc_fence_before();
  __syncthreads();
  if (warp == 1) { tc_fence_after(); tmem_dealloc(tbase, COLS); }
}

template <int H, bool kCpK>
inline void run_global_focus_v2(const CUtensorMap& m, const torch::Tensor& q, const torch::Tensor& w,
                                const torch::Tensor& k, const torch::Tensor& ks, const torch::Tensor& starts,
                                const torch::Tensor& ends, const torch::Tensor& live, const torch::Tensor& sids,
                                int capacity, int n_global, torch::Tensor& rates, torch::Tensor& fine,
                                torch::Tensor& scale_out, torch::Tensor& hint_out, torch::Tensor& ext_error,
                                bool check_ends, float* ds, int64_t* db, cudaStream_t st, bool pdl) {
  auto kern = global_focus_fused_v2_kernel<H, kCpK>;
  const size_t smem = sizeof(GlobalSmem2<H>) + 1024;
  const int dev = q.device().index();
  static int cached_cap[16] = {};
  int cap = (dev >= 0 && dev < 16) ? cached_cap[dev] : 0;
  if (cap == 0) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, int(smem)));
    C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
    int occ = 0;
    C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, kern, GF2_THREADS, smem));
    TORCH_CHECK(occ >= 1, "global_focus_fused_v2: kernel does not fit on an SM");
    occ = 1;  // 512 TMEM columns per CTA
    cap = at::cuda::getCurrentDeviceProperties()->multiProcessorCount * occ;
    if (dev >= 0 && dev < 16) cached_cap[dev] = cap;
  }
  const int nb = (n_global + GF2_QB - 1) / GF2_QB;
  const int grid = std::max(1, std::min(nb, cap));
  launch_ex(kern, grid, GF2_THREADS, smem, st, pdl, m, (const uint8_t*)q.data_ptr<uint8_t>(),
            (const float*)w.data_ptr<float>(), (const uint8_t*)k.data_ptr<uint8_t>(),
            (const float*)ks.data_ptr<float>(), (const int32_t*)starts.data_ptr<int32_t>(),
            (const int32_t*)ends.data_ptr<int32_t>(), (const int32_t*)live.data_ptr<int32_t>(),
            (const int64_t*)sids.data_ptr<int64_t>(), capacity, n_global, rates.data_ptr<float>(),
            fine.data_ptr<uint8_t>(), scale_out.data_ptr<float>(), hint_out.data_ptr<int32_t>(),
            ext_error.data_ptr<int32_t>(), int(check_ends), ds, db);
}

// rows = total rows (global + local interleaved 2+2); n_global = rows/2 global rows.  Same contract as v1.
inline void launch_global_focus_fused_v2(torch::Tensor q_u8, torch::Tensor weights, torch::Tensor k_u8,
                                         torch::Tensor kscale, torch::Tensor starts, torch::Tensor ends,
                                         torch::Tensor live, torch::Tensor sample_ids, torch::Tensor rates,
                                         torch::Tensor fine, torch::Tensor scale_out, torch::Tensor hint_out,
                                         torch::Tensor ext_error, c10::optional<torch::Tensor> dbg_scores,
                                         c10::optional<torch::Tensor> dbg_bits, int64_t rows, int64_t heads,
                                         int64_t capacity, bool use_cp_async_k = false, bool pdl = false) {
  TORCH_CHECK(heads == 32 || heads == 64, "heads must be 32 or 64");
  TORCH_CHECK(rows > 0 && rows % 4 == 0, "rows must be a positive multiple of 4");
  TORCH_CHECK(k_u8.dim() == 2 && k_u8.size(1) == 128, "k_u8 must be [NK,128]");
  TORCH_CHECK(capacity > 0 && capacity <= INT32_MAX, "bad capacity");
  chk_t(q_u8, at::kByte, rows * heads * 128, "q_u8");
  chk_t(weights, at::kFloat, rows * heads, "weights");
  chk_t(k_u8, at::kByte, 128, "k_u8");
  chk_t(kscale, at::kFloat, 1, "kscale");
  chk_t(starts, at::kInt, rows, "starts");
  chk_t(ends, at::kInt, rows, "ends");
  chk_t(live, at::kInt, 1, "live");
  chk_t(sample_ids, at::kLong, GF2_SAMPLES, "sample_ids");
  chk_t(rates, at::kFloat, rows * heads, "rates");
  chk_t(fine, at::kByte, rows * 128, "fine");
  chk_t(scale_out, at::kFloat, rows * 4, "scale_out");
  chk_t(hint_out, at::kInt, rows, "hint_out");
  chk_t(ext_error, at::kInt, 1, "ext_error");
  if (dbg_scores.has_value() && dbg_scores->defined()) chk_t(*dbg_scores, at::kFloat, rows * GF2_SAMPLES, "dbg_scores");
  if (dbg_bits.has_value() && dbg_bits->defined()) chk_t(*dbg_bits, at::kLong, rows * GF2_SAMPLES, "dbg_bits");
  c10::cuda::CUDAGuard guard(q_u8.device());
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  CUtensorMap m{};
  if (!use_cp_async_k) m = make_k_gather_map(k_u8);
  float* ds = opt_ptr<float>(dbg_scores);
  int64_t* db = opt_ptr<int64_t>(dbg_bits);
  const bool check_ends = (heads == 64);  // == launch_focus_pack_v2(is_local=false)
  const int n_global = int(rows / 2), cap = int(capacity);
  if (heads == 32) {
    if (use_cp_async_k)
      run_global_focus_v2<32, true>(m, q_u8, weights, k_u8, kscale, starts, ends, live, sample_ids, cap, n_global,
                                    rates, fine, scale_out, hint_out, ext_error, check_ends, ds, db, st, pdl);
    else
      run_global_focus_v2<32, false>(m, q_u8, weights, k_u8, kscale, starts, ends, live, sample_ids, cap, n_global,
                                     rates, fine, scale_out, hint_out, ext_error, check_ends, ds, db, st, pdl);
  } else {
    if (use_cp_async_k)
      run_global_focus_v2<64, true>(m, q_u8, weights, k_u8, kscale, starts, ends, live, sample_ids, cap, n_global,
                                    rates, fine, scale_out, hint_out, ext_error, check_ends, ds, db, st, pdl);
    else
      run_global_focus_v2<64, false>(m, q_u8, weights, k_u8, kscale, starts, ends, live, sample_ids, cap, n_global,
                                     rates, fine, scale_out, hint_out, ext_error, check_ends, ds, db, st, pdl);
  }
}

}  // namespace uni_v5_sm100
