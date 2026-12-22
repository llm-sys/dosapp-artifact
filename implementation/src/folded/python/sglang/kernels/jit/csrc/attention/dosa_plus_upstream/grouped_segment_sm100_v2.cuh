// grouped_segment_sm100.cuh
// Native SM100 (sm_100a, CUDA 13, -ftz=false -fmad=false) replacement for the Triton
// `grouped_segment_threshold_samples` kernel (selected_coarse.py). One code path serves
// GLM-5.2 (32768 rows) and DeepSeek-V3.2 / Dots3 (16384 rows). H does not enter this kernel.
//
// How it is matched to g1_triton_ptx.json (glm52_grouped_seg / deepseek_grouped_seg):
//   * MMA: tcgen05.mma.cta_group::1.kind::f8f6f4, A = 64x128 e4m3 proxy (smem, K-major),
//     B = 128x128 e4m3 SampleK tile (smem, K-major), D = f32 M=64 x N=128 in TMEM.
//     K=128 is issued as 4 x K32 in ascending order. The TTGIR has useD=%true on every
//     tc_gen5_mma, applied to a zero-initialized TMEM accumulator, so TMEM is zeroed with
//     tcgen05.st and enable_input_d=1 is used for all 4 MMAs (kZeroAcc=true, the default).
//   * TMEM read: tcgen05.ld.sync.aligned.16x32bx2 with immHalfSplitoff=64. This is the same
//     shape Triton uses. Row m sits in lane 32*(m/16) + m%16. Threads 0-15 read columns
//     [0,64) and threads 16-31 read columns [64,128).
//   * Epilogue: add.rn.f32(x, +0), then mul.rn.f32 (row scale), then mul.rn.f32 (ks).
//     There are no FMAs and no ftz. Every Triton branch reduces to
//     ((dot (+) +0) (x) s_row) (x) ks:
//       global : gd = dot + 0
//       uniform: ld = dot + 0
//       2-seg  : sum{sel,0} + 0. If the segment is in neither lane, the result is +0.
//       4-seg  : sum{sel,0,0,0}
//     Signed zero and NaN are canonicalized by the first add, and later +0 adds are idempotent.
//   * Packing: all 4 segment planes P_s[q] = LFine[min(Order[q],REAL-1)*4+s] are loaded once
//     per CTA. Each branch issues the same M64/N128/4xK32 instruction on the planes it needs:
//       global=1 plane, uniform={low}, 2-seg={low,low+1}, general={0..3}.
//     The value for each (q,n) is then selected exactly as Triton's where/sum does. Each MMA
//     output element depends only on its A row, its B column and its D element, so packing
//     the planes differently from Triton leaves the per-element dot unchanged.
//   * Output: [64 x 128] f32 tiles are written as 4 TMA stores of SW128 [32 f32 x 2 x 32]
//     boxes through a 3-D view {S, 2, ROWS/4} of Global / (Local + 2*S). The interleaved
//     2-global + 2-local row map becomes plain tile coordinates, and the row < ROWS mask
//     becomes TMA OOB clipping.
// Pipeline: 192 threads, 2 CTAs/SM, 256 TMEM cols (2 x 128-col slots).
//   warps 0-3: epilogue (TMEM quadrant w)
//   warp 4   : TMEM owner + MMA issue
//   warp 5   : TMA producer
// The SampleK stream is double-buffered. PDL trigger/wait is supported, and the launcher
// caches cudaFuncSetAttribute per device so it is safe under CUDA graph capture.
#pragma once
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include "tma_helpers.cuh"

#ifndef GSEG_TRITON_ZERO_ACC
#define GSEG_TRITON_ZERO_ACC 1   // 1 = mirror Triton TTGIR (zeroed TMEM + useD=1 on all 4 K32 MMAs)
#endif

namespace gseg_sm100 {
using namespace uni_v3_ptx;

constexpr int kThreads = 192;
constexpr int kTPC = 8;              // 128-sample tiles per CTA
constexpr int kStages = 2;           // SampleK smem stages
constexpr int kSlots = 2;            // TMEM accumulator slots (128 cols each)
constexpr uint32_t kTmemCols = 256;
constexpr uint32_t kTileBytesB = 128u * 128u;
// kind::f8f6f4 idesc: D=F32 (bit4), A=B=E4M3 (0), K-major both, N>>3 @17, M>>4 @24 -> M64 N128
constexpr uint32_t kIdesc = (1u << 4) | ((128u >> 3) << 17) | ((64u >> 4) << 24);
static_assert(kIdesc == 0x04200010u, "M64/N128 e4m3 idesc");
enum : int { kGlobal = 0, kUniform = 1, kTwoSeg = 2, kGeneral = 3 };

struct Smem {
  uint8_t a[4][64 * 128];          // 0      SW128 K-major A planes (global CTA: plane 0)
  uint8_t b[kStages][128 * 128];   // 32768  SW128 K-major SampleK tiles (TMA)
  uint8_t stage[4][64 * 128];      // 65536  SW128 f32 [64 rows x 32 cols] store boxes
  int32_t logical[kTPC * 128];     // 98304
  float ks[kTPC * 128];            // 102400
  float rs[64][4];                 // per row: LScale[(real*4+s)*4] (s=0..3) or GScale[row*4]
  int32_t thr[64][4];              // per row: end//4, (2*end)//4, (3*end)//4 (int32 wrap, trunc)
  int32_t ecl[64][2];              // per row: end_min / end_max contributions
  long long arow[64];              // real (local) or row (global); -1 => masked (zero-fill)
  int32_t mode[kTPC];
  int32_t low[kTPC];
  uint64_t full_b[kStages], empty_b[kStages], tfull[kSlots], tempty[kSlots];
  uint32_t tmem_base;
};
constexpr size_t kSmemBytes = sizeof(Smem) + 1024;
static_assert(offsetof(Smem, b) == 32768 && offsetof(Smem, stage) == 65536, "1024-B atoms");
static_assert(offsetof(Smem, logical) % 16 == 0 && offsetof(Smem, ks) % 16 == 0, "vector loads");
static_assert(2 * (kSmemBytes + 1024) <= 228 * 1024, "must fit 2 CTAs/SM");

// ------------------------------------ device primitives ------------------------------------
__device__ __forceinline__ uint8_t* smem_1024() {
  extern __shared__ __align__(16) uint8_t gseg_dsmem[];
  return gseg_dsmem + ((1024u - (smem_u32(gseg_dsmem) & 1023u)) & 1023u);
}
__device__ __forceinline__ void mbar_arrive1(uint64_t* b) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem_u32(b)) : "memory");
}
__device__ __forceinline__ void bar_epi() { asm volatile("bar.sync 1, 128;" ::: "memory"); }
__device__ __forceinline__ void cp_async16_zfill(void* s, const void* g, uint32_t nbytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
               :: "r"(smem_u32(s)), "l"(g), "r"(nbytes) : "memory");
}
__device__ __forceinline__ void cp_async_wait_all() { asm volatile("cp.async.wait_all;" ::: "memory"); }
__device__ __forceinline__ void fence_proxy_async() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
__device__ __forceinline__ void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
__device__ __forceinline__ void prefetch_tmap(const CUtensorMap* m) {
  asm volatile("prefetch.tensormap [%0];" :: "l"(reinterpret_cast<uint64_t>(m)) : "memory");
}
__device__ __forceinline__ void tma_load_2d(void* dst, const CUtensorMap* m, int c0, int c1, uint64_t* bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes"
               " [%0], [%1, {%2, %3}], [%4];"
               :: "r"(smem_u32(dst)), "l"(reinterpret_cast<uint64_t>(m)), "r"(c0), "r"(c1),
                  "r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ void tma_store_3d(const CUtensorMap* m, const void* src, int c0, int c1, int c2) {
  asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.tile.bulk_group [%0, {%1, %2, %3}], [%4];"
               :: "l"(reinterpret_cast<uint64_t>(m)), "r"(c0), "r"(c1), "r"(c2), "r"(smem_u32(src))
               : "memory");
}
__device__ __forceinline__ void bulk_commit() { asm volatile("cp.async.bulk.commit_group;" ::: "memory"); }
__device__ __forceinline__ void bulk_wait_read0() { asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory"); }
__device__ __forceinline__ void bulk_wait_all() { asm volatile("cp.async.bulk.wait_group 0;" ::: "memory"); }
__device__ __forceinline__ void tmem_alloc(uint32_t* dst, uint32_t n) {
  asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;"
               :: "r"(smem_u32(dst)), "r"(n) : "memory");
}
__device__ __forceinline__ void tmem_relinquish() {
  asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
}
__device__ __forceinline__ void tmem_dealloc(uint32_t a, uint32_t n) {
  asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" :: "r"(a), "r"(n) : "memory");
}
__device__ __forceinline__ void tc_fence_before() { asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory"); }
__device__ __forceinline__ void tc_fence_after() { asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory"); }
__device__ __forceinline__ void umma_f8(uint32_t d, uint64_t a, uint64_t b, uint32_t idesc, uint32_t acc) {
  asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %4, 0;\n\t"
               "tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], %1, %2, %3, p;\n\t}"
               :: "r"(d), "l"(a), "l"(b), "r"(idesc), "r"(acc) : "memory");
}
__device__ __forceinline__ void umma_commit(uint64_t* bar) {
  asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];"
               :: "r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ void tmem_wait_ld() { asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void tmem_wait_st() { asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory"); }
template <int N> __device__ __forceinline__ void reg_fence(uint32_t* r) {   // pin uses after wait::ld
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+r"(r[i]));
}
// Triton shape: 16x32bx2, immHalfSplitoff = 64. Thread t: lane (t&15), column +64*(t>>4); reg j = col + j.
__device__ __forceinline__ void tmem_ld16x2_x32(uint32_t ta, uint32_t* r) {
  asm volatile("tcgen05.ld.sync.aligned.16x32bx2.x32.b32 "
               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
               "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, [%32], 64;"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]), "=r"(r[4]), "=r"(r[5]), "=r"(r[6]),
                 "=r"(r[7]), "=r"(r[8]), "=r"(r[9]), "=r"(r[10]), "=r"(r[11]), "=r"(r[12]), "=r"(r[13]),
                 "=r"(r[14]), "=r"(r[15]), "=r"(r[16]), "=r"(r[17]), "=r"(r[18]), "=r"(r[19]),
                 "=r"(r[20]), "=r"(r[21]), "=r"(r[22]), "=r"(r[23]), "=r"(r[24]), "=r"(r[25]),
                 "=r"(r[26]), "=r"(r[27]), "=r"(r[28]), "=r"(r[29]), "=r"(r[30]), "=r"(r[31])
               : "r"(ta) : "memory");
}
__device__ __forceinline__ void tmem_st16x2_x32_zero(uint32_t ta) {
  asm volatile("tcgen05.st.sync.aligned.16x32bx2.x32.b32 [%0], 64, "
               "{%1,%1,%1,%1,%1,%1,%1,%1,%1,%1,%1,%1,%1,%1,%1,%1,"
               "%1,%1,%1,%1,%1,%1,%1,%1,%1,%1,%1,%1,%1,%1,%1,%1};"
               :: "r"(ta), "r"(0u) : "memory");
}
// UMMA smem descriptor: K-major SWIZZLE_128B, 8x128-B atoms (SBO=1024), SM100 version=1.
// +2 on the start field == +32 B == next K32 slice.
__device__ __forceinline__ uint64_t sdesc_sw128(uint32_t saddr) {
  uint64_t d = uint64_t((saddr & 0x3FFFFu) >> 4);
  d |= uint64_t(1) << 16;
  d |= uint64_t(1024 >> 4) << 32;
  d |= uint64_t(1) << 46;
  d |= uint64_t(2) << 61;
  return d;
}
// PTX-pinned numerics (add.rn.f32 / mul.rn.f32, never contracted or folded)
__device__ __forceinline__ float fadd0_rn(float x) {
  float r; asm("add.rn.f32 %0, %1, 0f00000000;" : "=f"(r) : "f"(x)); return r;
}
__device__ __forceinline__ float fmul_rn(float a, float b) {
  float r; asm("mul.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r;
}
__device__ __forceinline__ float sel4(uint32_t sg, float a, float b, float c, float d) {
  return sg == 0u ? a : (sg == 1u ? b : (sg == 2u ? c : d));
}
// Triton int32 `(k * e) // 4`: wrapping multiply, truncating signed divide (arith.divsi)
__device__ __forceinline__ int32_t q4(int32_t e, uint32_t k) { return int32_t(uint32_t(e) * k) / 4; }
__device__ __forceinline__ int seg3(int32_t L, int32_t e) {
  return int(L >= e / 4) + int(L >= q4(e, 2u)) + int(L >= q4(e, 3u));
}

template <bool kZeroAcc>
__device__ __forceinline__ void release_slot(Smem& s, uint32_t tq, uint32_t slot, int lane) {
  if constexpr (kZeroAcc) {
    tmem_st16x2_x32_zero(tq + slot * 128u);
    tmem_st16x2_x32_zero(tq + slot * 128u + 32u);
    tmem_wait_st();
  }
  tc_fence_before();
  __syncwarp();
  if (lane == 0) mbar_arrive1(&s.tempty[slot]);
}

// ------------------------------------------ kernel ------------------------------------------
// grid = (2*groups, (S/128)/kTPC); blockIdx.x < groups: global group, else local group.
template <bool kZeroAcc>
__global__ void __launch_bounds__(kThreads, 2) grouped_segment_sm100_kernel(
    const __grid_constant__ CUtensorMap tm_k,    // SampleK [S,128] u8, box {128,128}, SW128
    const __grid_constant__ CUtensorMap tm_g,    // Global view {S,2,ROWS/4} f32, box {32,2,32}, SW128
    const __grid_constant__ CUtensorMap tm_l,    // (Local + 2S) view, same geometry
    const uint8_t* __restrict__ gfine, const float* __restrict__ gscale,
    const uint8_t* __restrict__ lfine, const float* __restrict__ lscale,
    const float* __restrict__ sscale, const long long* __restrict__ slogical,
    const long long* __restrict__ order, const int32_t* __restrict__ ends,
    int32_t* __restrict__ coverage, int cov_off, int rows, long long real, int groups) {
  Smem& s = *reinterpret_cast<Smem*>(smem_1024());
  const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
  const bool is_local = int(blockIdx.x) >= groups;
  const int g = is_local ? int(blockIdx.x) - groups : int(blockIdx.x);
  const int tile0 = int(blockIdx.y) * kTPC;

  if (t == 0) {
    for (int i = 0; i < kStages; ++i) { mbar_init(&s.full_b[i], 1); mbar_init(&s.empty_b[i], 1); }
    for (int i = 0; i < kSlots; ++i) { mbar_init(&s.tfull[i], 1); mbar_init(&s.tempty[i], 4); }
    mbar_fence_init();
    prefetch_tmap(&tm_k);
    prefetch_tmap(is_local ? &tm_l : &tm_g);
  }
  if (warp == 4) { tmem_alloc(&s.tmem_base, kTmemCols); tmem_relinquish(); }
  tc_fence_before(); __syncthreads(); tc_fence_after();
  const uint32_t tbase = s.tmem_base;
  pdl_trigger();   // successors may take only slots this grid never needs
  pdl_wait();      // every input below may be produced by the predecessor

  if (warp == 5 && lane == 0) {   // first SampleK stages (fresh barriers, no empty wait)
    for (int i = 0; i < kStages && i < kTPC; ++i) {
      mbar_expect_tx(&s.full_b[i], kTileBytesB);
      tma_load_2d(s.b[i], &tm_k, 0, (tile0 + i) * 128, &s.full_b[i]);
    }
  }
  if (t < 64) {                   // per-row metadata (exact Triton masks / defaults)
    const int m = t, vrow = g * 64 + m;
    const int row = (vrow >> 1) * 4 + (is_local ? 2 : 0) + (vrow & 1);
    const bool ok = row < rows;
    float r4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    long long ar = -1;
    int32_t e = 0;
    if (!is_local) {
      if (ok) { ar = row; r4[0] = __ldg(gscale + (long long)row * 4); }
    } else if (ok) {
      const long long o = __ldg(order + row);
      ar = o < real - 1 ? o : real - 1;                     // tl.minimum(Order[row], REAL-1)
      e = __ldg(ends + row);
#pragma unroll
      for (int sg = 0; sg < 4; ++sg) r4[sg] = __ldg(lscale + (ar * 4 + sg) * 4);
    }
    s.arow[m] = ar;
#pragma unroll
    for (int sg = 0; sg < 4; ++sg) s.rs[m][sg] = r4[sg];
    s.thr[m][0] = e / 4; s.thr[m][1] = q4(e, 2u); s.thr[m][2] = q4(e, 3u); s.thr[m][3] = 0;
    s.ecl[m][0] = ok ? e : INT_MAX;                          // where(row<ROWS, ends, 2147483647)
    s.ecl[m][1] = ok ? e : -INT_MAX;                         // where(row<ROWS, ends, -2147483647)
  }
  for (int idx = t; idx < kTPC * 128; idx += kThreads) {
    const int n = tile0 * 128 + idx;
    s.ks[idx] = __ldg(sscale + n);
    if (is_local) {
      // All three comparisons are against signed int32 values divided by
      // four. Saturating only the integer comparison operand preserves the
      // ordering even for out-of-domain coordinates and wrapping endpoints.
      const long long id = __ldg(slogical + n);
      s.logical[idx] = id < INT_MIN ? INT_MIN : (id > INT_MAX ? INT_MAX : int32_t(id));
    }
  }
  __syncthreads();

  {                                // A planes: SW128 K-major, masked rows zero-filled
    const int nchunks = (is_local ? 4 : 1) * 512;
    const uint8_t* fine = is_local ? lfine : gfine;
    for (int c = t; c < nchunks; c += kThreads) {
      const int p = c >> 9, m = (c >> 3) & 63, ch = c & 7;
      const long long r = s.arow[m];
      const long long src_row = is_local ? r * 4 + p : r;
      const uint8_t* src = (r >= 0) ? fine + src_row * 128 + ch * 16 : fine;
      cp_async16_zfill(&s.a[p][m * 128 + ((ch ^ (m & 7)) << 4)], src, r >= 0 ? 16u : 0u);
    }
  }
  if (is_local) {                  // per-tile branch decision (verbatim Triton integer logic)
    for (int i = warp; i < kTPC; i += kThreads / 32) {
      int emn = min(s.ecl[lane][0], s.ecl[lane + 32][0]);
      int emx = max(s.ecl[lane][1], s.ecl[lane + 32][1]);
      int32_t lmn = INT_MAX, lmx = INT_MIN;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const int32_t x = s.logical[i * 128 + lane + 32 * k];
        lmn = x < lmn ? x : lmn;
        lmx = x > lmx ? x : lmx;
      }
      emn = __reduce_min_sync(0xffffffffu, emn);
      emx = __reduce_max_sync(0xffffffffu, emx);
      lmn = __reduce_min_sync(0xffffffffu, lmn);
      lmx = __reduce_max_sync(0xffffffffu, lmx);
      const int low = seg3(lmn, emx), high = seg3(lmx, emn);
      const bool uni = low == high;
      const bool two = (emn >= 0) && (emx <= 715827882) && (high == low + 1);
      if (lane == 0) {
        s.mode[i] = uni ? kUniform : (two ? kTwoSeg : kGeneral);
        s.low[i] = low;
        if (coverage != nullptr) coverage[(long long)(cov_off + g) * 32 + tile0 + i] = uni ? 1 : 0;
      }
    }
  } else if (t < kTPC) {
    s.mode[t] = kGlobal; s.low[t] = 0;
  }
  if (kZeroAcc && warp < 4) {      // Triton: zero-initialized TMEM accumulator
    const uint32_t tq = tbase + (uint32_t(32 * warp) << 16);
#pragma unroll
    for (int sl = 0; sl < kSlots; ++sl) {
      tmem_st16x2_x32_zero(tq + uint32_t(sl) * 128u);
      tmem_st16x2_x32_zero(tq + uint32_t(sl) * 128u + 32u);
    }
    tmem_wait_st();
  }
  cp_async_wait_all();
  fence_proxy_async();             // generic (cp.async) writes -> async proxy (tcgen05.mma)
  tc_fence_before(); __syncthreads(); tc_fence_after();

  if (warp == 4) {                 // ------------------------- MMA issuer -------------------------
    if (lane == 0) {
      const uint32_t a0 = smem_u32(&s.a[0][0]);
      uint32_t u = 0;
      for (int i = 0; i < kTPC; ++i) {
        const int st = i % kStages;
        mbar_wait_parity(&s.full_b[st], uint32_t(i / kStages) & 1u);
        tc_fence_after();
        const uint64_t bd = sdesc_sw128(smem_u32(s.b[st]));
        const int mode = s.mode[i], lo = s.low[i];
        const int nuse = mode == kGeneral ? 4 : (mode == kTwoSeg ? 2 : 1);
        const int p0 = (mode == kGeneral || mode == kGlobal) ? 0 : lo;
        for (int k = 0; k < nuse; ++k, ++u) {
          const uint32_t slot = u & 1u;
          mbar_wait_parity(&s.tempty[slot], ((u >> 1) & 1u) ^ 1u);
          tc_fence_after();
          const uint64_t ad = sdesc_sw128(a0 + uint32_t(p0 + k) * 8192u);
          const uint32_t d = tbase + slot * 128u;
#pragma unroll
          for (int kk = 0; kk < 4; ++kk)              // 4 x K32, ascending (== Triton)
            umma_f8(d, ad + uint64_t(2 * kk), bd + uint64_t(2 * kk), kIdesc,
                    kZeroAcc ? 1u : uint32_t(kk));
          umma_commit(&s.tfull[slot]);
        }
        umma_commit(&s.empty_b[st]);
      }
      for (int i = (kTPC > kStages ? kTPC - kStages : 0); i < kTPC; ++i)   // drain async arrives
        mbar_wait_parity(&s.empty_b[i % kStages], uint32_t(i / kStages) & 1u);
    }
    __syncwarp();
  } else if (warp == 5) {          // ------------------------ TMA producer ------------------------
    if (lane == 0) {
      for (int i = kStages; i < kTPC; ++i) {
        const int st = i % kStages;
        mbar_wait_parity(&s.empty_b[st], (uint32_t(i / kStages) & 1u) ^ 1u);
        mbar_expect_tx(&s.full_b[st], kTileBytesB);
        tma_load_2d(s.b[st], &tm_k, 0, (tile0 + i) * 128, &s.full_b[st]);
      }
    }
    __syncwarp();
  } else {                         // ---------------------- epilogue (w0..3) ----------------------
    const int m = 16 * warp + (lane & 15);
    const int h = lane >> 4;
    const uint32_t tq = tbase + (uint32_t(32 * warp) << 16);
    const float r0 = s.rs[m][0], r1 = s.rs[m][1], r2 = s.rs[m][2], r3 = s.rs[m][3];
    const int32_t T1 = s.thr[m][0], T2 = s.thr[m][1], T3 = s.thr[m][2];
    const CUtensorMap* om = is_local ? &tm_l : &tm_g;
    uint8_t* const stg = &s.stage[0][0];
    uint8_t* const my_row = stg + m * 128;
    uint32_t u = 0;
    for (int i = 0; i < kTPC; ++i) {
      const int mode = s.mode[i], lo = s.low[i];
      const int nb = i * 128 + 64 * h;
      const float4* ks4 = reinterpret_cast<const float4*>(s.ks + nb);
      if (t == 0) bulk_wait_read0();                   // previous tile's boxes fully read
      bar_epi();
      if (mode <= kUniform) {      // global / uniform: one plane, row-constant scale, zero-spill
        const float rsv = (mode == kGlobal) ? r0 : sel4(uint32_t(lo), r0, r1, r2, r3);
        const uint32_t slot = u & 1u;
        mbar_wait_parity(&s.tfull[slot], (u >> 1) & 1u);
        tc_fence_after();
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
          uint32_t d[32];
          tmem_ld16x2_x32(tq + slot * 128u + 32u * uint32_t(hh), d);
          tmem_wait_ld();
          reg_fence<32>(d);
          if (hh == 1) release_slot<kZeroAcc>(s, tq, slot, lane);
          const int cb = 2 * h + hh;
#pragma unroll
          for (int c = 0; c < 8; ++c) {
            const float4 kq = ks4[8 * hh + c];
            const float v0 = fmul_rn(fmul_rn(fadd0_rn(__uint_as_float(d[4 * c + 0])), rsv), kq.x);
            const float v1 = fmul_rn(fmul_rn(fadd0_rn(__uint_as_float(d[4 * c + 1])), rsv), kq.y);
            const float v2 = fmul_rn(fmul_rn(fadd0_rn(__uint_as_float(d[4 * c + 2])), rsv), kq.z);
            const float v3 = fmul_rn(fmul_rn(fadd0_rn(__uint_as_float(d[4 * c + 3])), rsv), kq.w);
            *reinterpret_cast<float4*>(my_row + cb * 8192 + ((c ^ (m & 7)) << 4)) = make_float4(v0, v1, v2, v3);
          }
        }
        ++u;
      } else if (mode == kTwoSeg) {
        // Here nonnegative, non-wrapping endpoints guarantee that every
        // real row can only choose lo or lo+1. The sole deciding boundary
        // is exactly q4(end,lo+1). Keep the first plane in registers while
        // consuming the second, then stage the final FP32 product once.
        const int32_t cut = lo == 0 ? T1 : (lo == 1 ? T2 : T3);
        const float left = sel4(lo, r0, r1, r2, r3);
        const float right = sel4(lo + 1, r0, r1, r2, r3);
        uint32_t first[64];
        const uint32_t slot0 = u & 1u;
        mbar_wait_parity(&s.tfull[slot0], (u >> 1) & 1u);
        tc_fence_after();
#pragma unroll
        for (int hh = 0; hh < 2; ++hh)
          tmem_ld16x2_x32(tq + slot0 * 128u + 32u * uint32_t(hh), first + hh * 32);
        tmem_wait_ld();
        reg_fence<32>(first);
        reg_fence<32>(first + 32);
        release_slot<kZeroAcc>(s, tq, slot0, lane);
        ++u;
        const uint32_t slot1 = u & 1u;
        mbar_wait_parity(&s.tfull[slot1], (u >> 1) & 1u);
        tc_fence_after();
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
          uint32_t second[32];
          tmem_ld16x2_x32(tq + slot1 * 128u + 32u * uint32_t(hh), second);
          tmem_wait_ld();
          reg_fence<32>(second);
          if (hh == 1) release_slot<kZeroAcc>(s, tq, slot1, lane);
          const int cb = 2 * h + hh;
#pragma unroll
          for (int c = 0; c < 8; ++c) {
            float values[4];
            const int j = hh * 32 + 4 * c;
#pragma unroll
            for (int v = 0; v < 4; ++v) {
              const bool high = s.logical[nb + j + v] >= cut;
              const uint32_t chosen = high ? second[4*c + v] : first[j + v];
              const float dot = fadd0_rn(__uint_as_float(chosen));
              values[v] = fmul_rn(fmul_rn(dot, high ? right : left), s.ks[nb + j + v]);
            }
            *reinterpret_cast<float4*>(my_row + cb * 8192 + ((c ^ (m & 7)) << 4)) =
                make_float4(values[0], values[1], values[2], values[3]);
          }
        }
        ++u;
      } else {                     // general: all four segment planes
        uint32_t segw[4] = {0u, 0u, 0u, 0u};
        const int2* L2 = reinterpret_cast<const int2*>(s.logical + nb);
#pragma unroll
        for (int c = 0; c < 32; ++c) {
          const int2 L = L2[c];
          const uint32_t s0 = uint32_t(L.x >= T1) + uint32_t(L.x >= T2) + uint32_t(L.x >= T3);
          const uint32_t s1 = uint32_t(L.y >= T1) + uint32_t(L.y >= T2) + uint32_t(L.y >= T3);
          const int j = 2 * c;
          segw[j >> 4] |= (s0 << (2 * (j & 15))) | (s1 << (2 * ((j + 1) & 15)));
        }
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
          const int cb = 2 * h + hh;
#pragma unroll
          for (int c = 0; c < 8; ++c) {
            *reinterpret_cast<float4*>(my_row + cb * 8192 + ((c ^ (m & 7)) << 4)) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
          }
        }
        for (int k = 0; k < 4; ++k, ++u) {
          const uint32_t p = uint32_t(k);
          const uint32_t slot = u & 1u;
          mbar_wait_parity(&s.tfull[slot], (u >> 1) & 1u);
          tc_fence_after();
#pragma unroll
          for (int hh = 0; hh < 2; ++hh) {
            uint32_t d[32];
            tmem_ld16x2_x32(tq + slot * 128u + 32u * uint32_t(hh), d);
            tmem_wait_ld();
            reg_fence<32>(d);
            if (hh == 1) release_slot<kZeroAcc>(s, tq, slot, lane);
            const int cb = 2 * h + hh;
#pragma unroll
            for (int c = 0; c < 8; ++c) {
              float4* dst = reinterpret_cast<float4*>(my_row + cb * 8192 + ((c ^ (m & 7)) << 4));
              const int j0 = 32 * hh + 4 * c;
              const uint32_t sw = segw[j0 >> 4] >> (2 * (j0 & 15));
              float4 cur = *dst;
              if ((sw & 3u) == p) cur.x = __uint_as_float(d[4 * c + 0]);
              if (((sw >> 2) & 3u) == p) cur.y = __uint_as_float(d[4 * c + 1]);
              if (((sw >> 4) & 3u) == p) cur.z = __uint_as_float(d[4 * c + 2]);
              if (((sw >> 6) & 3u) == p) cur.w = __uint_as_float(d[4 * c + 3]);
              *dst = cur;
            }
          }
        }
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
          const int cb = 2 * h + hh;
#pragma unroll
          for (int c = 0; c < 8; ++c) {
            float4* dst = reinterpret_cast<float4*>(my_row + cb * 8192 + ((c ^ (m & 7)) << 4));
            const float4 cur = *dst;
            const float4 kq = ks4[8 * hh + c];
            const int j0 = 32 * hh + 4 * c;
            const uint32_t sw = segw[j0 >> 4] >> (2 * (j0 & 15));
            const float v0 = fmul_rn(fmul_rn(fadd0_rn(cur.x), sel4(sw & 3u, r0, r1, r2, r3)), kq.x);
            const float v1 = fmul_rn(fmul_rn(fadd0_rn(cur.y), sel4((sw >> 2) & 3u, r0, r1, r2, r3)), kq.y);
            const float v2 = fmul_rn(fmul_rn(fadd0_rn(cur.z), sel4((sw >> 4) & 3u, r0, r1, r2, r3)), kq.z);
            const float v3 = fmul_rn(fmul_rn(fadd0_rn(cur.w), sel4((sw >> 6) & 3u, r0, r1, r2, r3)), kq.w);
            *dst = make_float4(v0, v1, v2, v3);
          }
        }
      }
      fence_proxy_async();
      bar_epi();
      if (t == 0) {
        const int c0 = (tile0 + i) * 128;
#pragma unroll
        for (int cb = 0; cb < 4; ++cb) tma_store_3d(om, stg + cb * 8192, c0 + 32 * cb, 0, g * 32);
        bulk_commit();
      }
    }
    if (t == 0) bulk_wait_all();
  }
  tc_fence_before();
  __syncthreads();
  if (warp == 4) { tc_fence_after(); tmem_dealloc(tbase, kTmemCols); }
}

// ------------------------------------------ host side ------------------------------------------
using EncodeTiledFn = CUresult (*)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*,
                                   const cuuint64_t*, const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave,
                                   CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
inline EncodeTiledFn encode_fn() {
  static EncodeTiledFn fn = [] {
    void* p = nullptr;
    cudaDriverEntryPointQueryResult q = cudaDriverEntryPointSymbolNotFound;
    C10_CUDA_CHECK(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &q));
    TORCH_CHECK(q == cudaDriverEntryPointSuccess && p != nullptr, "cuTensorMapEncodeTiled unavailable");
    return reinterpret_cast<EncodeTiledFn>(p);
  }();
  return fn;
}
inline CUtensorMap make_k_map(const void* base, int64_t S) {
  CUtensorMap m;
  const cuuint64_t dims[2] = {128, cuuint64_t(S)};
  const cuuint64_t strides[1] = {128};
  const cuuint32_t box[2] = {128, 128};
  const cuuint32_t es[2] = {1, 1};
  const CUresult r = encode_fn()(&m, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<void*>(base), dims, strides,
                                 box, es, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                                 CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled(SampleK) failed: ", int(r));
  return m;
}
// row = 4*i + 2*loc + j  ->  view {n: S, j: 2, i: ROWS/4} at base (+2S floats for Local)
inline CUtensorMap make_out_map(void* base, int64_t S, int64_t rows) {
  CUtensorMap m;
  const cuuint64_t dims[3] = {cuuint64_t(S), 2, cuuint64_t(rows / 4)};
  const cuuint64_t strides[2] = {cuuint64_t(S) * 4, cuuint64_t(S) * 16};
  const cuuint32_t box[3] = {32, 2, 32};
  const cuuint32_t es[3] = {1, 1, 1};
  const CUresult r = encode_fn()(&m, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 3, base, dims, strides, box, es,
                                 CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                                 CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled(out) failed: ", int(r));
  return m;
}
constexpr bool kZeroAccSel = GSEG_TRITON_ZERO_ACC != 0;
// Cached per device: done once (e.g. during warm-up), never re-issued inside graph capture.
inline void configure_once(int dev) {
  constexpr int kMaxDev = 64;
  static std::once_flag flags[kMaxDev];
  auto body = [] {
    auto kern = grouped_segment_sm100_kernel<kZeroAccSel>;
    C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, int(kSmemBytes)));
    C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
  };
  if (dev >= 0 && dev < kMaxDev) std::call_once(flags[dev], body); else body();
}
inline void chk(const torch::Tensor& x, const c10::Device& dev, int64_t min_numel, const char* name) {
  TORCH_CHECK(x.defined() && x.is_cuda() && x.device() == dev && x.is_contiguous() && x.numel() >= min_numel,
              name, ": wrong device/layout/size");
}
inline void chk_dt(const torch::Tensor& x, at::ScalarType dt, const char* name) {
  TORCH_CHECK(x.scalar_type() == dt, name, ": wrong dtype");
}
}  // namespace gseg_sm100

// Drop-in for grouped_segment_threshold_samples[grid](GFine, GScale, LFine, LScale, SampleK, SampleScale,
// SampleLogical, Order, Ends, Global, Local, GlobalCompare, Coverage, REAL, ROWS, COVERAGE_OFFSET,
// TRACK_COVERAGE, S). GlobalCompare is unused, as in Triton. Requires ROWS % 4 == 0 and S % 1024 == 0.
inline void launch_grouped_segment_sm100(
    torch::Tensor gfine, torch::Tensor gscale, torch::Tensor lfine, torch::Tensor lscale,
    torch::Tensor sample_k, torch::Tensor sample_scale, torch::Tensor sample_logical,
    torch::Tensor order, torch::Tensor ends, torch::Tensor global_out, torch::Tensor local_out,
    c10::optional<torch::Tensor> global_compare, c10::optional<torch::Tensor> coverage,
    int64_t real, int64_t rows, int64_t coverage_offset, bool track_coverage, int64_t S, bool pdl) {
  using namespace gseg_sm100;
  (void)global_compare;
  TORCH_CHECK(rows > 0 && rows % 4 == 0 && rows <= (int64_t(1) << 30), "ROWS must be a positive multiple of 4");
  TORCH_CHECK(S > 0 && S % (128 * kTPC) == 0 && S <= (int64_t(1) << 24), "S must be a multiple of 1024");
  TORCH_CHECK(real >= 1, "REAL must be >= 1");
  const c10::Device dev = global_out.device();
  const int64_t groups = (rows + 127) / 128;
  chk(gfine, dev, rows * 128, "GFine");          TORCH_CHECK(gfine.element_size() == 1, "GFine: 1-byte e4m3");
  chk(gscale, dev, (rows - 1) * 4 + 1, "GScale"); chk_dt(gscale, at::kFloat, "GScale");
  chk(lfine, dev, real * 4 * 128, "LFine");      TORCH_CHECK(lfine.element_size() == 1, "LFine: 1-byte e4m3");
  chk(lscale, dev, real * 16 - 3, "LScale");     chk_dt(lscale, at::kFloat, "LScale");
  chk(sample_k, dev, S * 128, "SampleK");        TORCH_CHECK(sample_k.element_size() == 1, "SampleK: 1-byte e4m3");
  chk(sample_scale, dev, S, "SampleScale");      chk_dt(sample_scale, at::kFloat, "SampleScale");
  chk(sample_logical, dev, S, "SampleLogical");  chk_dt(sample_logical, at::kLong, "SampleLogical");
  chk(order, dev, rows, "Order");                chk_dt(order, at::kLong, "Order");
  chk(ends, dev, rows, "Ends");                  chk_dt(ends, at::kInt, "Ends");
  chk(global_out, dev, rows * S, "Global");      chk_dt(global_out, at::kFloat, "Global");
  chk(local_out, dev, rows * S, "Local");        chk_dt(local_out, at::kFloat, "Local");
  int32_t* cov = nullptr;
  if (track_coverage) {
    TORCH_CHECK(coverage.has_value() && coverage->defined(), "TRACK_COVERAGE requires Coverage");
    TORCH_CHECK(coverage_offset >= 0, "COVERAGE_OFFSET must be >= 0");
    chk(*coverage, dev, (coverage_offset + groups) * 32, "Coverage");
    chk_dt(*coverage, at::kInt, "Coverage");
    cov = coverage->data_ptr<int32_t>();
  }
  c10::cuda::CUDAGuard guard(dev);
  TORCH_CHECK(at::cuda::getCurrentDeviceProperties()->major == 10, "grouped_segment_sm100 requires sm_100a");
  configure_once(dev.index());
  cudaStream_t st = at::cuda::getCurrentCUDAStream();

  const CUtensorMap tm_k = make_k_map(sample_k.data_ptr(), S);
  const CUtensorMap tm_g = make_out_map(global_out.data_ptr(), S, rows);
  const CUtensorMap tm_l = make_out_map(static_cast<float*>(local_out.data_ptr()) + 2 * S, S, rows);

  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(unsigned(2 * groups), unsigned((S / 128) / kTPC), 1);
  cfg.blockDim = dim3(unsigned(kThreads), 1, 1);
  cfg.dynamicSmemBytes = kSmemBytes;
  cfg.stream = st;
  cfg.attrs = pdl ? at : nullptr;
  cfg.numAttrs = pdl ? 1u : 0u;
  C10_CUDA_CHECK(cudaLaunchKernelEx(
      &cfg, grouped_segment_sm100_kernel<kZeroAccSel>, tm_k, tm_g, tm_l,
      static_cast<const uint8_t*>(gfine.data_ptr()), gscale.data_ptr<float>(),
      static_cast<const uint8_t*>(lfine.data_ptr()), lscale.data_ptr<float>(),
      sample_scale.data_ptr<float>(), reinterpret_cast<const long long*>(sample_logical.data_ptr<int64_t>()),
      reinterpret_cast<const long long*>(order.data_ptr<int64_t>()), ends.data_ptr<int32_t>(), cov,
      int(coverage_offset), int(rows), static_cast<long long>(real), int(groups)));
}
