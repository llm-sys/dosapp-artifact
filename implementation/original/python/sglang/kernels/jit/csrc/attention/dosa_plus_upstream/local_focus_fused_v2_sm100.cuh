// local_focus_fused_v2_sm100.cuh -- v2 fused native SM100 local_sample + focus_pack_local_v2 (bit-exact with v1)
// sm_100a, CUDA 13, --ftz=false -fmad=false.  One CTA per local row, 6 warps (192 thr):
//   w0     : Q (cp.async16) + K producer (TMA gather4 or cp.async16), 2 K stages
//   w1     : TMEM alloc (128 cols) + single-thread tcgen05.mma (N = H); H=32: 4 acc buffers, H=64: 2
//   w2..w5 : (a) meta chunk (warp-2), all four chunks in parallel  (b) TMEM epilogue, lane quarter (warp&3)
//            (c) focus segment (warp-2)
// Occupancy: H=32 -> 55 KB smem, <=80 regs, 4 CTAs/SM (16 epilogue warps/SM); H=64 -> 68 KB, <=112 regs, 3 CTAs/SM.
// SMEM aliasing: phys[] lives inside bits[] (tile tt's phys is consumed by the producer before tile tt's epilogue
// writes bits; for H=64 phys sits in the upper half, overlapping only tiles <= tt), score overwrites ks in place.
#pragma once
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp8.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <type_traits>
#include "tma_helpers.cuh"

namespace uni_v5_sm100 {
using namespace uni_v3_ptx;

template <int H> using bits_t = std::conditional_t<H == 64, uint64_t, uint32_t>;
constexpr uint32_t kCanonNaN = 0x7fc00000u;  // float("nan")
constexpr unsigned kFull = 0xffffffffu;

// ------------------------------- device primitives -------------------------------
__device__ __forceinline__ uint8_t* dyn_smem_1024() {
  extern __shared__ __align__(1024) uint8_t uni_v5_dsmem[];
  return uni_v5_dsmem + ((1024u - (smem_u32(uni_v5_dsmem) & 1023u)) & 1023u);
}
__device__ __forceinline__ void mbar_arrive(uint64_t* b) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem_u32(b)) : "memory");
}
template <int ID> __device__ __forceinline__ void bar_named128() {
  asm volatile("bar.sync %0, 128;" :: "n"(ID) : "memory");
}
__device__ __forceinline__ void cp_async16(void* s, const void* g) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(smem_u32(s)), "l"(g) : "memory");
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
__device__ __forceinline__ void cp_async_wait_all() { asm volatile("cp.async.wait_group 0;" ::: "memory"); }
__device__ __forceinline__ void cp_async_wait_1() { asm volatile("cp.async.wait_group 1;" ::: "memory"); }
__device__ __forceinline__ void fence_proxy_async() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
__device__ __forceinline__ void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
__device__ __forceinline__ void prefetch_tmap(const CUtensorMap* m) {
  asm volatile("prefetch.tensormap [%0];" :: "l"(reinterpret_cast<uint64_t>(m)) : "memory");
}
// 4 arbitrary rows of K [NK,128] (box {128,1}, SWIZZLE_128B) -> 512 B at dst
__device__ __forceinline__ void tma_gather4(void* dst, const CUtensorMap* m, int r0, int r1, int r2, int r3,
                                            uint64_t* bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile::gather4.mbarrier::complete_tx::bytes"
               " [%0], [%1, {%2, %3, %4, %5, %6}], [%7];"
               :: "r"(smem_u32(dst)), "l"(reinterpret_cast<uint64_t>(m)), "r"(0), "r"(r0), "r"(r1), "r"(r2),
                  "r"(r3), "r"(smem_u32(bar)) : "memory");
}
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
__device__ __forceinline__ void tmem_ld_x32(uint32_t ta, uint32_t* r) {
  asm volatile("tcgen05.ld.sync.aligned.32x32b.x32.b32 "
               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
               "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, [%32];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]), "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7]),
                 "=r"(r[8]), "=r"(r[9]), "=r"(r[10]), "=r"(r[11]), "=r"(r[12]), "=r"(r[13]), "=r"(r[14]),
                 "=r"(r[15]), "=r"(r[16]), "=r"(r[17]), "=r"(r[18]), "=r"(r[19]), "=r"(r[20]), "=r"(r[21]),
                 "=r"(r[22]), "=r"(r[23]), "=r"(r[24]), "=r"(r[25]), "=r"(r[26]), "=r"(r[27]), "=r"(r[28]),
                 "=r"(r[29]), "=r"(r[30]), "=r"(r[31])
               : "r"(ta));
}
// UMMA SMEM descriptor: K-major, SWIZZLE_128B, 8x128B atoms (SBO = 1024 B), SM100 version = 1.
__device__ __forceinline__ uint64_t sdesc_sw128(uint32_t saddr) {
  uint64_t d = uint64_t((saddr & 0x3FFFFu) >> 4);
  d |= uint64_t(1) << 16;
  d |= uint64_t(1024 >> 4) << 32;
  d |= uint64_t(1) << 46;
  d |= uint64_t(2) << 61;
  return d;
}
// kind::f8f6f4 idesc: D=F32, A=B=E4M3, both K-major, N>>3 @17, M>>4 @24
template <int N> __host__ __device__ constexpr uint32_t idesc_e4m3_m128() {
  return (1u << 4) | (uint32_t(N >> 3) << 17) | (uint32_t(128 >> 4) << 24);
}
__host__ __device__ __forceinline__ uint32_t sw128(uint32_t r, uint32_t b) {
  return r * 128u + ((((b >> 4) ^ r) & 7u) << 4) + (b & 15u);
}

// G1 epilogue for QP independent (query) chains of one key row -- per chain identical to v1 key_epilogue:
// d = dot*ks (mul.rn); p = fmaxf(d,0)*w (mul.rn); score = add.rn chain p0+...+p(H-1); bits = OR(d>0);
// allfin = all d finite  ( (bits(d)&0x7f800000)==0x7f800000  <=>  !(|d| < inf) ).
template <int H, int QP>
__device__ __forceinline__ void key_epilogue_multi(const uint32_t* r, const float ksv, const float* w_smem,
                                                   float* score, bits_t<H>* bits, bool* allfin) {
  float acc[QP];
  uint32_t blo[QP], bhi[QP];
  bool nf[QP];
#pragma unroll
  for (int u = 0; u < QP; ++u) { acc[u] = 0.0f; blo[u] = 0u; bhi[u] = 0u; nf[u] = false; }
#pragma unroll
  for (int h4 = 0; h4 < H / 4; ++h4) {
#pragma unroll
    for (int u = 0; u < QP; ++u) {
      const float4 w4 = reinterpret_cast<const float4*>(w_smem + u * H)[h4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int h = h4 * 4 + j;
        const float wh = (j == 0) ? w4.x : (j == 1) ? w4.y : (j == 2) ? w4.z : w4.w;
        const float d = __fmul_rn(__uint_as_float(r[u * H + h]), ksv);
        nf[u] |= !(fabsf(d) < INFINITY);
        if (d > 0.0f) {
          if (h < 32) blo[u] |= (1u << (h & 31)); else bhi[u] |= (1u << (h & 31));
        }
        const float p = __fmul_rn(fmaxf(d, 0.0f), wh);
        acc[u] = (h == 0) ? p : __fadd_rn(acc[u], p);
      }
    }
  }
#pragma unroll
  for (int u = 0; u < QP; ++u) {
    score[u] = acc[u];
    allfin[u] = !nf[u];
    if constexpr (H == 64) bits[u] = (uint64_t(bhi[u]) << 32) | uint64_t(blo[u]);
    else bits[u] = blo[u];
  }
}

// Bitonic network, 16 keys, descending (fully unrolled, register resident).
__device__ __forceinline__ void sort16_desc(uint32_t (&v)[16]) {
#pragma unroll
  for (int ks = 1; ks <= 4; ++ks) {
#pragma unroll
    for (int js = ks - 1; js >= 0; --js) {
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        const int l = i ^ (1 << js);
        if (l > i) {
          const uint32_t a = v[i], b = v[l];
          const uint32_t hi = (a > b) ? a : b;
          const uint32_t lo = (a > b) ? b : a;
          if ((i & (1 << ks)) == 0) { v[i] = hi; v[l] = lo; } else { v[i] = lo; v[l] = hi; }
        }
      }
    }
  }
}

// focus_pack_{local,global}_v2 warp body with an exact sort-based cut.
// v1 loop: m = max alive key; remove ALL alive == m (eq); stop when rem <= eq (cut = m).  With each lane's finite
// keys sorted descending (non-finite -> 0 at the tail), "alive" is a suffix of the sorted list, the lane max is its
// head and all keys == m are its leading run, so popping heads reproduces exactly the same (m, eq) sequence.
template <int H>
__device__ __forceinline__ void focus_cut_warp_v2(const float* __restrict__ scs, const bits_t<H>* __restrict__ bts,
                                                  const int lane, int& my_valid, int& my_bad, int& den, int& num0,
                                                  int& num1) {
  float r[16];
  uint32_t sk[16];
  uint32_t fin_m = 0u;
  int nv = 0, nbad = 0;
#pragma unroll
  for (int g = 0; g < 4; ++g) {
    const float4 rv = reinterpret_cast<const float4*>(scs)[g * 32 + lane];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int k = g * 4 + j;
      const float x = (j == 0) ? rv.x : (j == 1) ? rv.y : (j == 2) ? rv.z : rv.w;
      r[k] = x;
      const bool fin = fabsf(x) < INFINITY;
      if (fin) fin_m |= (1u << k);
      sk[k] = fin ? f32_ord(x) : 0u;
      nv += int(fin);
      nbad += int(isnan(x) || (x == INFINITY));
    }
  }
  my_valid = __reduce_add_sync(kFull, nv);
  my_bad = __reduce_add_sync(kFull, nbad);
  sort16_desc(sk);
  int rem = max(1, (my_valid * 2 + 99) / 100);
  float cut = -INFINITY;
#pragma unroll 1
  for (int it = 0; it < 11; ++it) {
    const uint32_t m = __reduce_max_sync(kFull, sk[0]);
    if (m == 0u) break;
    int my_eq = 0;
    bool c = (sk[0] == m);
    while (__any_sync(kFull, c)) {
      if (c) {
#pragma unroll
        for (int k = 0; k < 15; ++k) sk[k] = sk[k + 1];
        sk[15] = 0u;
        ++my_eq;
      }
      c = (sk[0] == m);
    }
    const int eq = __reduce_add_sync(kFull, my_eq);
    if (rem <= eq) { cut = ord_f32(m); break; }
    rem -= eq;
  }
  uint32_t fmask = 0u;
#pragma unroll
  for (int k = 0; k < 16; ++k) if (((fin_m >> k) & 1u) && r[k] >= cut) fmask |= (1u << k);
  den = __reduce_add_sync(kFull, __popc(fmask));
  uint32_t blo[16], bhi[(H == 64) ? 16 : 1];
#pragma unroll
  for (int k = 0; k < 16; ++k) {
    const int e = (k >> 2) * 128 + lane * 4 + (k & 3);
    const bool hit = (fmask >> k) & 1u;
    if constexpr (H == 64) {
      const uint64_t v = hit ? bts[e] : 0ull;
      blo[k] = uint32_t(v); bhi[k] = uint32_t(v >> 32);
    } else {
      blo[k] = hit ? bts[e] : 0u;
    }
  }
  num0 = 0; num1 = 0;
#pragma unroll
  for (int k = 0; k < 16; ++k) {
    uint32_t bal = __ballot_sync(kFull, (fmask >> k) & 1u);
    while (bal) {
      const int src = __ffs(bal) - 1;
      num0 += int((__shfl_sync(kFull, blo[k], src) >> lane) & 1u);
      if constexpr (H == 64) num1 += int((__shfl_sync(kFull, bhi[k], src) >> lane) & 1u);
      bal &= (bal - 1u);
    }
  }
}

// ------------------------------- local fused kernel v2 -------------------------------
constexpr int LF2_TILE = 128, LF2_KEYS = 2048, LF2_NT = 16, LF2_STAGES = 2, LF2_THREADS = 192;
template <int H> __host__ __device__ constexpr int lf2_nacc() { return (H == 32) ? 4 : 2; }

template <int H> struct __align__(1024) LocalSmem2 {
  uint8_t k[LF2_STAGES][LF2_TILE * 128];  // SW128 K-major A tiles
  uint8_t q[H * 128];                     // SW128 K-major B tile (N = H rows)
  bits_t<H> bits[LF2_KEYS];               // int32 phys[] aliased inside (see header)
  float ks[LF2_KEYS];                     // ks[idx], overwritten in place by score[idx]
  uint32_t good[LF2_KEYS / 32];
  alignas(16) float w[H];
  alignas(16) float f_wr[4][H];
  float f_max[4][4];
  int f_base_ok[4], f_hw_ok[4], f_q_ok[4];
  uint64_t k_full[LF2_STAGES], k_empty[LF2_STAGES], acc_full[lf2_nacc<H>()], acc_empty[lf2_nacc<H>()],
      meta_full[4], q_full;
  uint32_t tmem_base;
};
static_assert((sizeof(LocalSmem2<32>) + 2048) * 4 <= 233472, "H=32 must fit 4 CTAs/SM");
static_assert((sizeof(LocalSmem2<64>) + 2048) * 3 <= 233472, "H=64 must fit 3 CTAs/SM");

template <int H>
__device__ __forceinline__ void focus_local_smem_v2(LocalSmem2<H>& s, const int row, const int seg, const int lane,
                                                    float* __restrict__ rates, uint8_t* __restrict__ fine,
                                                    float* __restrict__ scale_out, int32_t* __restrict__ hint_out,
                                                    int32_t* __restrict__ ext_error) {
  const int t = seg * 32 + lane;
  const float w0 = s.w[lane];
  float w1 = 0.f;
  if constexpr (H == 64) w1 = s.w[32 + lane];
  const int out_r = row * 4 + seg;
  int my_valid, my_bad, den, num0, num1;
  focus_cut_warp_v2<H>(s.ks + seg * 512, s.bits + seg * 512, lane, my_valid, my_bad, den, num0, num1);
  if (lane == 0 && my_bad) atomicOr(ext_error, 1);
  const bool bg = (my_bad == 0) && (my_valid > 0) && (den > 0);
  if (lane == 0) s.f_base_ok[seg] = int(bg);
  const float inv_d = float(max(den, 1));
  const float rt0 = bg ? ptx_div_full(float(num0), inv_d) : NAN;
  rates[int64_t(out_r) * H + lane] = rt0;
  s.f_wr[seg][lane] = __fmul_rn(w0, rt0);
  bool ok_h = (fabsf(w0) < INFINITY) && (fabsf(rt0) < INFINITY) && (rt0 >= 0.f) && (rt0 <= 1.f);
  if constexpr (H == 64) {
    const float rt1 = bg ? ptx_div_full(float(num1), inv_d) : NAN;
    rates[int64_t(out_r) * H + 32 + lane] = rt1;
    s.f_wr[seg][32 + lane] = __fmul_rn(w1, rt1);
    ok_h &= (fabsf(w1) < INFINITY) && (fabsf(rt1) < INFINITY) && (rt1 >= 0.f) && (rt1 <= 1.f);
  }
  if (__ballot_sync(kFull, !ok_h) && lane == 0) s.f_hw_ok[seg] = 0;
  bar_named128<1>();

  // vec[sg] for dim t: same 4 chains (h = w*(H/4)+j ascending) as v1.  v1's q_ok term is dropped: a NaN Q byte
  // makes its fmul NaN and NaN survives every add.rn, so q_ok==false already implies !(|vec| < inf).
  float wsum[4][4];
#pragma unroll
  for (int sg = 0; sg < 4; ++sg)
#pragma unroll
    for (int w = 0; w < 4; ++w) wsum[sg][w] = 0.f;
#pragma unroll
  for (int w = 0; w < 4; ++w) {
#pragma unroll
    for (int j4 = 0; j4 < H / 16; ++j4) {
      float4 wr[4];
#pragma unroll
      for (int sg = 0; sg < 4; ++sg) wr[sg] = reinterpret_cast<const float4*>(&s.f_wr[sg][w * (H / 4)])[j4];
#pragma unroll
      for (int jj = 0; jj < 4; ++jj) {
        const int h = w * (H / 4) + j4 * 4 + jj;
        const uint8_t qv = s.q[sw128(uint32_t(h), uint32_t(t))];
        __nv_fp8_e4m3 fq; *reinterpret_cast<uint8_t*>(&fq) = qv;
        const float qf = float(fq);
#pragma unroll
        for (int sg = 0; sg < 4; ++sg) {
          const float wv = (jj == 0) ? wr[sg].x : (jj == 1) ? wr[sg].y : (jj == 2) ? wr[sg].z : wr[sg].w;
          wsum[sg][w] = __fadd_rn(wsum[sg][w], __fmul_rn(qf, wv));
        }
      }
    }
  }
  float vec[4];
#pragma unroll
  for (int sg = 0; sg < 4; ++sg) {
    vec[sg] = __fadd_rn(__fadd_rn(wsum[sg][0], wsum[sg][1]), __fadd_rn(wsum[sg][2], wsum[sg][3]));
    const float av = fabsf(vec[sg]);
    const bool vok = av < INFINITY;
    if (__ballot_sync(kFull, !vok) && lane == 0) atomicAnd(&s.f_hw_ok[sg], 0);
    const uint32_t au = vok ? __float_as_uint(av) : 0u;
    const float amax = __uint_as_float(__reduce_max_sync(kFull, au));
    if (lane == 0) s.f_max[sg][seg] = amax;
  }
  bar_named128<1>();

  uint8_t q_bytes[4];
  float sc_arr[4];
#pragma unroll
  for (int sg = 0; sg < 4; ++sg) {
    const float mx = fmaxf(fmaxf(s.f_max[sg][0], s.f_max[sg][1]), fmaxf(s.f_max[sg][2], s.f_max[sg][3]));
    const float sc = (mx > 0.f) ? ptx_div_full(mx, 448.0f) : 1.0f;
    sc_arr[sg] = sc;
    const bool ag = (s.f_base_ok[sg] != 0) && (s.f_hw_ok[sg] != 0) && (sc > 0.f) && (sc < INFINITY);
    __nv_fp8_e4m3 q_fp8(ag ? ptx_div_full(vec[sg], sc) : 0.0f);
    if (__ballot_sync(kFull, !(fabsf(float(q_fp8)) < INFINITY)) && lane == 0) atomicAnd(&s.f_q_ok[sg], 0);
    q_bytes[sg] = *reinterpret_cast<uint8_t*>(&q_fp8);
  }
  bar_named128<1>();

#pragma unroll
  for (int sg = 0; sg < 4; ++sg) {
    const int out_row = row * 4 + sg;
    const float sc = sc_arr[sg];
    const bool fg = (s.f_base_ok[sg] != 0) && (s.f_hw_ok[sg] != 0) && (s.f_q_ok[sg] != 0) && (sc > 0.f) &&
                    (sc < INFINITY);
    fine[int64_t(out_row) * 128 + t] = fg ? q_bytes[sg] : 0u;
    if (t < 4) scale_out[int64_t(out_row) * 4 + t] = (t == 0) ? (fg ? sc : 1.0f) : 0.0f;
    if (t == 0) hint_out[out_row] = fg ? 2 : 0;
  }
}

template <int H, bool kCpK>
__global__ void __launch_bounds__(LF2_THREADS, (H == 32) ? 4 : 3) local_focus_fused_v2_kernel(
    const __grid_constant__ CUtensorMap tmap_k, const uint8_t* __restrict__ q_u8, const float* __restrict__ wts,
    const uint8_t* __restrict__ k_u8, const float* __restrict__ kscale, const int64_t* __restrict__ inverse,
    const int32_t* __restrict__ ends, const int32_t* __restrict__ words, float* __restrict__ rates,
    uint8_t* __restrict__ fine, float* __restrict__ scale_out, int32_t* __restrict__ hint_out,
    int32_t* __restrict__ ext_error, float* __restrict__ dbg_scores, int64_t* __restrict__ dbg_bits) {
  constexpr int NACC = lf2_nacc<H>();
  constexpr uint32_t COLS = uint32_t(NACC * H);
  constexpr uint32_t IDESC = idesc_e4m3_m128<H>();
  static_assert(COLS == 128u, "TMEM columns");
  LocalSmem2<H>& s = *reinterpret_cast<LocalSmem2<H>*>(dyn_smem_1024());
  int32_t* const phys = reinterpret_cast<int32_t*>(s.bits) + ((H == 64) ? LF2_KEYS : 0);
  const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
  const int row = (int(blockIdx.x) >> 1) * 4 + 2 + (int(blockIdx.x) & 1);

  if (t == 0) {
#pragma unroll
    for (int i = 0; i < LF2_STAGES; ++i) { mbar_init(&s.k_full[i], 1); mbar_init(&s.k_empty[i], 1); }
#pragma unroll
    for (int i = 0; i < NACC; ++i) { mbar_init(&s.acc_full[i], 1); mbar_init(&s.acc_empty[i], 4); }
#pragma unroll
    for (int i = 0; i < 4; ++i) mbar_init(&s.meta_full[i], 1);
    mbar_init(&s.q_full, 1);
    mbar_fence_init();
    if constexpr (!kCpK) prefetch_tmap(&tmap_k);
  }
  if (t >= 64 && t < 68) { s.f_hw_ok[t - 64] = 1; s.f_q_ok[t - 64] = 1; }
  if (warp == 1) { tmem_alloc(&s.tmem_base, COLS); tmem_relinquish(); }
  tc_fence_before();
  __syncthreads();
  tc_fence_after();
  const uint32_t tbase = s.tmem_base;
  pdl_trigger();
  pdl_wait();

  if (warp == 0) {  // ---------------- Q + K producer ----------------
    const uint8_t* qsrc = q_u8 + int64_t(row) * H * 128;
    for (int c = lane; c < H * 8; c += 32)
      cp_async16(s.q + sw128(uint32_t(c >> 3), uint32_t((c & 7) * 16)), qsrc + c * 16);
    cp_async_commit();
    for (int h = lane; h < H; h += 32) s.w[h] = __ldg(wts + int64_t(row) * H + h);
    cp_async_wait_all();
    fence_proxy_async();
    __syncwarp();
    if (lane == 0) mbar_arrive(&s.q_full);
#pragma unroll 1
    for (int tt = 0; tt < LF2_NT; ++tt) {
      const int st = tt % LF2_STAGES;
      if ((tt & 3) == 0) mbar_wait_parity(&s.meta_full[tt >> 2], 0);
      mbar_wait_parity(&s.k_empty[st], uint32_t(((tt / LF2_STAGES) & 1) ^ 1));
      const int4 p = reinterpret_cast<const int4*>(phys + tt * LF2_TILE)[lane];
      if constexpr (!kCpK) {
        if (lane == 0) mbar_expect_tx(&s.k_full[st], uint32_t(LF2_TILE * 128));
        __syncwarp();
        tma_gather4(s.k[st] + lane * 512, &tmap_k, p.x, p.y, p.z, p.w, &s.k_full[st]);
      } else {
        const int pr[4] = {p.x, p.y, p.z, p.w};
#pragma unroll
        for (int jj = 0; jj < 4; ++jj)
#pragma unroll
          for (int ch = 0; ch < 8; ++ch)
            cp_async16(s.k[st] + sw128(uint32_t(lane * 4 + jj), uint32_t(ch * 16)),
                       k_u8 + int64_t(pr[jj]) * 128 + ch * 16);
        cp_async_commit();
        if (tt > 0) {
          cp_async_wait_1();
          fence_proxy_async();
          __syncwarp();
          if (lane == 0) mbar_arrive(&s.k_full[(tt - 1) % LF2_STAGES]);
        }
      }
    }
    if constexpr (kCpK) {
      cp_async_wait_all();
      fence_proxy_async();
      __syncwarp();
      if (lane == 0) mbar_arrive(&s.k_full[(LF2_NT - 1) % LF2_STAGES]);
    }
  } else if (warp == 1) {  // ---------------- MMA issuer ----------------
    if (lane == 0) {
      mbar_wait_parity(&s.q_full, 0);
      tc_fence_after();
      const uint64_t bd = sdesc_sw128(smem_u32(s.q));
#pragma unroll 1
      for (int tt = 0; tt < LF2_NT; ++tt) {
        const int st = tt % LF2_STAGES, b = tt % NACC;
        mbar_wait_parity(&s.k_full[st], uint32_t((tt / LF2_STAGES) & 1));
        mbar_wait_parity(&s.acc_empty[b], uint32_t(((tt / NACC) & 1) ^ 1));
        tc_fence_after();
        const uint64_t ad = sdesc_sw128(smem_u32(s.k[st]));
#pragma unroll
        for (int kk = 0; kk < 4; ++kk)  // chained 4 x K32, first enable_input_d = 0 (G1)
          umma_f8(tbase + uint32_t(b * H), ad + 2u * kk, bd + 2u * kk, IDESC, uint32_t(kk));
        umma_commit(&s.k_empty[st]);
        umma_commit(&s.acc_full[b]);
      }
    }
    __syncwarp();
  } else {  // ---------------- warps 2..5: meta -> epilogue -> focus ----------------
    const int ew = warp - 2, qq = warp & 3;
    {  // (a) meta, chunk c = ew; all four chunks run concurrently
      const int c = ew;
      const int en_i = __ldg(ends + row);
      if (c == 0 && lane == 0 && (en_i < 12288 || en_i > 1048576)) atomicOr(ext_error, 512);
      const uint32_t end_u32 = uint32_t(en_i);
      int32_t p[16];
      float kv[16];
      uint32_t gmask = 0u;
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        const uint32_t idx = uint32_t(c * 512 + j * 32 + lane);
        const uint32_t wv = uint32_t(__ldg(words + idx));
        const uint32_t b0 = idx * end_u32;                    // u32 wrap == Triton
        const uint32_t lo = b0 >> 11;
        const uint32_t span = ((b0 + end_u32) >> 11) - lo;
        const uint32_t logical = lo + __umulhi(wv, span);     // mul.hi.u32
        const bool gd = logical < end_u32;
        gmask |= uint32_t(gd) << j;
        p[j] = gd ? int32_t(__ldg(reinterpret_cast<const long long*>(inverse) + int32_t(logical))) : 0;
      }
#pragma unroll
      for (int j = 0; j < 16; ++j) kv[j] = ((gmask >> j) & 1u) ? __ldg(kscale + p[j]) : 0.0f;
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        const int idx = c * 512 + j * 32 + lane;
        phys[idx] = p[j];
        s.ks[idx] = kv[j];
        const uint32_t gm = __ballot_sync(kFull, (gmask >> j) & 1u);
        if (lane == 0) s.good[c * 16 + j] = gm;
      }
      __syncwarp();
      if (lane == 0) mbar_arrive(&s.meta_full[c]);
    }
    // (b) epilogue: TMEM lane quarter qq
    mbar_wait_parity(&s.q_full, 0);
#pragma unroll 1
    for (int tt = 0; tt < LF2_NT; ++tt) {
      const int b = tt % NACC;
      if ((tt & 3) == 0) mbar_wait_parity(&s.meta_full[tt >> 2], 0);
      mbar_wait_parity(&s.acc_full[b], uint32_t((tt / NACC) & 1));
      tc_fence_after();
      uint32_t r[H];
      const uint32_t ta = tbase + (uint32_t(qq * 32) << 16) + uint32_t(b * H);
      tmem_ld_x32(ta, r);
      if constexpr (H == 64) tmem_ld_x32(ta + 32u, r + 32);
      tmem_wait_ld();
      tc_fence_before();
      __syncwarp();
      if (lane == 0) mbar_arrive(&s.acc_empty[b]);
      const int idx = tt * LF2_TILE + qq * 32 + lane;
      float acc;
      bits_t<H> bits;
      bool allfin;
      key_epilogue_multi<H, 1>(r, s.ks[idx], s.w, &acc, &bits, &allfin);
      const bool good = (s.good[idx >> 5] >> lane) & 1u;
      const float sc = (good && allfin && fabsf(acc) < INFINITY) ? acc : __uint_as_float(kCanonNaN);
      s.ks[idx] = sc;      // score in place of ks (same thread, same index)
      s.bits[idx] = bits;  // overwrites phys of tiles already issued
      if (dbg_scores) dbg_scores[int64_t(row) * LF2_KEYS + idx] = sc;
      if (dbg_bits) dbg_bits[int64_t(row) * LF2_KEYS + idx] = int64_t(uint64_t(bits));
    }
    bar_named128<1>();
    focus_local_smem_v2<H>(s, row, ew, lane, rates, fine, scale_out, hint_out, ext_error);  // (c)
  }
  tc_fence_before();
  __syncthreads();
  if (warp == 1) { tc_fence_after(); tmem_dealloc(tbase, COLS); }
}

// ------------------------------- host side -------------------------------
using EncodeTiledFn = CUresult (*)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*,
                                   const cuuint64_t*, const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave,
                                   CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
inline EncodeTiledFn get_encode_tiled() {
  static EncodeTiledFn fn = [] {
    void* p = nullptr;
    cudaDriverEntryPointQueryResult q = cudaDriverEntryPointSymbolNotFound;
    C10_CUDA_CHECK(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &q));
    TORCH_CHECK(q == cudaDriverEntryPointSuccess && p != nullptr, "cuTensorMapEncodeTiled unavailable");
    return reinterpret_cast<EncodeTiledFn>(p);
  }();
  return fn;
}
inline CUtensorMap make_k_gather_map(const torch::Tensor& k) {
  CUtensorMap m;
  const cuuint64_t dims[2] = {128, cuuint64_t(k.size(0))};
  const cuuint64_t strides[1] = {128};
  const cuuint32_t box[2] = {128, 1};
  const cuuint32_t es[2] = {1, 1};
  const CUresult r = get_encode_tiled()(&m, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, k.data_ptr(), dims, strides, box, es,
                                        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                                        CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", int(r));
  return m;
}
template <typename Kern, typename... Args>
inline void launch_ex(Kern kern, int grid, int block, size_t smem, cudaStream_t st, bool pdl, Args... args) {
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(unsigned(grid));
  cfg.blockDim = dim3(unsigned(block));
  cfg.dynamicSmemBytes = smem;
  cfg.stream = st;
  cfg.attrs = pdl ? at : nullptr;
  cfg.numAttrs = pdl ? 1u : 0u;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kern, args...));
}
inline void chk_t(const torch::Tensor& x, at::ScalarType dt, int64_t min_numel, const char* name) {
  TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.scalar_type() == dt && x.numel() >= min_numel, name,
              ": wrong device/dtype/layout/size");
}
template <typename T> inline T* opt_ptr(const c10::optional<torch::Tensor>& t) {
  return (t.has_value() && t->defined()) ? t->data_ptr<T>() : nullptr;
}

template <int H, bool kCpK>
inline void run_local_focus_v2(const CUtensorMap& m, const torch::Tensor& q, const torch::Tensor& w,
                               const torch::Tensor& k, const torch::Tensor& ks, const torch::Tensor& inv,
                               const torch::Tensor& ends, const torch::Tensor& words, torch::Tensor& rates,
                               torch::Tensor& fine, torch::Tensor& scale_out, torch::Tensor& hint_out,
                               torch::Tensor& ext_error, float* ds, int64_t* db, int blocks, cudaStream_t st,
                               bool pdl) {
  auto kern = local_focus_fused_v2_kernel<H, kCpK>;
  const size_t smem = sizeof(LocalSmem2<H>) + 1024;
  const int dev = q.device().index();
  static int cached_occ[16] = {};
  int occ = (dev >= 0 && dev < 16) ? cached_occ[dev] : 0;
  if (occ == 0) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, int(smem)));
    C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
    C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, kern, LF2_THREADS, smem));
    TORCH_CHECK(occ >= 1, "local_focus_fused_v2: kernel does not fit on an SM");
    if (dev >= 0 && dev < 16) cached_occ[dev] = occ;
  }
  launch_ex(kern, blocks, LF2_THREADS, smem, st, pdl, m, (const uint8_t*)q.data_ptr<uint8_t>(),
            (const float*)w.data_ptr<float>(), (const uint8_t*)k.data_ptr<uint8_t>(),
            (const float*)ks.data_ptr<float>(), (const int64_t*)inv.data_ptr<int64_t>(),
            (const int32_t*)ends.data_ptr<int32_t>(), (const int32_t*)words.data_ptr<int32_t>(),
            rates.data_ptr<float>(), fine.data_ptr<uint8_t>(), scale_out.data_ptr<float>(),
            hint_out.data_ptr<int32_t>(), ext_error.data_ptr<int32_t>(), ds, db);
}

// rows = total rows (global + local interleaved 2+2); grid = rows/2 local rows.  Same contract as v1.
inline void launch_local_focus_fused_v2(torch::Tensor q_u8, torch::Tensor weights, torch::Tensor k_u8,
                                        torch::Tensor kscale, torch::Tensor inverse, torch::Tensor ends,
                                        torch::Tensor words, torch::Tensor rates, torch::Tensor fine,
                                        torch::Tensor scale_out, torch::Tensor hint_out, torch::Tensor ext_error,
                                        c10::optional<torch::Tensor> dbg_scores,
                                        c10::optional<torch::Tensor> dbg_bits, int64_t rows, int64_t heads,
                                        bool use_cp_async_k = false, bool pdl = false) {
  TORCH_CHECK(heads == 32 || heads == 64, "heads must be 32 or 64");
  TORCH_CHECK(rows > 0 && rows % 4 == 0, "rows must be a positive multiple of 4");
  TORCH_CHECK(k_u8.dim() == 2 && k_u8.size(1) == 128, "k_u8 must be [NK,128]");
  chk_t(q_u8, at::kByte, rows * heads * 128, "q_u8");
  chk_t(weights, at::kFloat, rows * heads, "weights");
  chk_t(k_u8, at::kByte, 128, "k_u8");
  chk_t(kscale, at::kFloat, 1, "kscale");
  chk_t(inverse, at::kLong, 1, "inverse");
  chk_t(ends, at::kInt, rows, "ends");
  chk_t(words, at::kInt, LF2_KEYS, "words");
  chk_t(rates, at::kFloat, rows * 4 * heads, "rates");
  chk_t(fine, at::kByte, rows * 4 * 128, "fine");
  chk_t(scale_out, at::kFloat, rows * 16, "scale_out");
  chk_t(hint_out, at::kInt, rows * 4, "hint_out");
  chk_t(ext_error, at::kInt, 1, "ext_error");
  if (dbg_scores.has_value() && dbg_scores->defined()) chk_t(*dbg_scores, at::kFloat, rows * LF2_KEYS, "dbg_scores");
  if (dbg_bits.has_value() && dbg_bits->defined()) chk_t(*dbg_bits, at::kLong, rows * LF2_KEYS, "dbg_bits");
  c10::cuda::CUDAGuard guard(q_u8.device());
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  CUtensorMap m{};
  if (!use_cp_async_k) m = make_k_gather_map(k_u8);
  float* ds = opt_ptr<float>(dbg_scores);
  int64_t* db = opt_ptr<int64_t>(dbg_bits);
  const int blocks = int(rows / 2);
  if (heads == 32) {
    if (use_cp_async_k)
      run_local_focus_v2<32, true>(m, q_u8, weights, k_u8, kscale, inverse, ends, words, rates, fine, scale_out,
                                   hint_out, ext_error, ds, db, blocks, st, pdl);
    else
      run_local_focus_v2<32, false>(m, q_u8, weights, k_u8, kscale, inverse, ends, words, rates, fine, scale_out,
                                    hint_out, ext_error, ds, db, blocks, st, pdl);
  } else {
    if (use_cp_async_k)
      run_local_focus_v2<64, true>(m, q_u8, weights, k_u8, kscale, inverse, ends, words, rates, fine, scale_out,
                                   hint_out, ext_error, ds, db, blocks, st, pdl);
    else
      run_local_focus_v2<64, false>(m, q_u8, weights, k_u8, kscale, inverse, ends, words, rates, fine, scale_out,
                                    hint_out, ext_error, ds, db, blocks, st, pdl);
  }
}

}  // namespace uni_v5_sm100
