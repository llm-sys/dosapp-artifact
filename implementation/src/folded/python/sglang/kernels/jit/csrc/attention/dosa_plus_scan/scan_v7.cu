#include "primitives.cuh"
#include <cfloat>
namespace astra_threshold {
using dosa_next_h4::Barrier;
using dosa_next_h4::load_tmem;
#ifndef V5_CONSUMERS
#define V5_CONSUMERS 4
#endif
#ifndef V5_WARP_BARRIER
#define V5_WARP_BARRIER 1
#endif
#ifndef V5_PROD_META
#define V5_PROD_META 1
#endif
#ifndef V5_SAT_PAIRS
#define V5_SAT_PAIRS 0
#endif
#ifndef V5_PREFETCH
#define V5_PREFETCH 1
#endif
#ifndef DSA_COUNT
#define DSA_COUNT 1
#endif
#ifndef V6_ALT_WG
#define V6_ALT_WG 1
#endif
#ifndef V6_MAGIC_PRMT
#define V6_MAGIC_PRMT 1
#endif
#ifndef V7_OWNER_STORE
#define V7_OWNER_STORE 1
#endif
#ifndef V7_META_PREPASS
#define V7_META_PREPASS 1
#endif
#ifndef V7_EVICT_FIRST
#define V7_EVICT_FIRST 0
#endif
__device__ __forceinline__ uint64_t v7_policy() {
  uint64_t p = 0;
#if V7_EVICT_FIRST
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
#endif
  return p;
}
__device__ __forceinline__ void v7_st(unsigned* d, unsigned v, uint64_t pol) {
#if V7_EVICT_FIRST
  asm volatile("st.global.L1::no_allocate.L2::cache_hint.b32 [%0], %1, %2;" :: "l"(d), "r"(v), "l"(pol) : "memory");
#else
  *d = v;
#endif
}
static_assert(V5_CONSUMERS == 4 || V5_CONSUMERS == 2, "V5_CONSUMERS must be 2 or 4");
static_assert(!V6_ALT_WG || (V5_CONSUMERS == 2 && V5_PROD_META == 1), "V6_ALT_WG requires V5_CONSUMERS==2 && V5_PROD_META==1");
constexpr int Consumers = V5_CONSUMERS;
constexpr int ProdWarp = Consumers * 4;
constexpr int MmaWarp = Consumers * 4 + 1;
constexpr int Threads = (Consumers * 4 + 2) * 32;
constexpr int Ring = 4;
constexpr int RelaxedColumns = 128;
constexpr int RelaxedKeysPerWG = 128 / Consumers;
constexpr int WordsPerWG = RelaxedKeysPerWG / 32;
constexpr int RelaxedMinBlocks = 2;

__device__ __forceinline__ void logical_wait(const Barrier& barrier, int phase) {
  uint32_t address = uint32_t(__cvta_generic_to_shared(&barrier));
  asm volatile("{ .reg .pred ready; again: "
      "mbarrier.try_wait.parity.shared::cta.b64 ready,[%0],%1,0x989680; "
      "@!ready bra again; }"::"r"(address),"r"(phase):"memory");
}

#if DSA_COUNT
#define CNT_ARG ,int& cnt
#define CNT_PASS ,my_cnt
#define CNT_ADD(x) (cnt += (x))
#else
#define CNT_ARG
#define CNT_PASS
#define CNT_ADD(x) ((void)0)
#endif

struct RelaxedArguments {
  const float *tau, *gain, *scale;
  const int *starts, *ends, *live;
  const int64_t *inverse;
  unsigned *words;
  int *error;
  int rows, padded, capacity, nwords, partitions, inverse_size, route;
  int* attempted;
  const int* phys32;
  const uint4* kmeta;
  const int* first_elig_tile;
};

struct alignas(1024) RelaxedShared {
  alignas(1024) uint8_t fine[RelaxedColumns * 128];
  alignas(1024) uint8_t key[Ring][128 * 128];
  alignas(16) float scale[Ring][128];
  alignas(16) int physical[Ring][128];
#if V5_PROD_META
  alignas(16) uint4 meta[Ring][4];
#endif
  float tau[RelaxedColumns];
  int starts[128], ends[128], range[2], common[4];
#if DSA_COUNT
  int cnt[128];
#endif
  Barrier full_q, full_k[Ring], empty_k[Ring], full_mma[2], empty_mma[2];
  uint32_t tm;
};

__device__ __forceinline__ bool v5_make_sat_params(float T, float& sat_k, float& sat_c) {
  unsigned bits = __float_as_uint(T);
  if (bits == 0x7f800000u) { // +inf (used by padded rows in scan_tau)
    sat_k = 1.0f; sat_c = -FLT_MAX;
    return true;
  }
  unsigned exp_bits = (bits >> 23) & 0xffu;
  if (exp_bits < 24u || exp_bits == 255u) {
    sat_k = 0.f; sat_c = 0.f;
    return false;
  }
  unsigned mant = bits & 0x7fffffu;
  bool neg = (bits >> 31) != 0u;
  unsigned biased_k = (!neg && mant == 0u) ? (278u - exp_bits) : (277u - exp_bits);
  sat_k = __uint_as_float(biased_k << 23);
  sat_c = __fmaf_rn(-T, sat_k, 1.0f);
  return true;
}

#ifndef V7_SAT_X2
#define V7_SAT_X2 0
#endif
#ifndef V7_TMEM_X32
#define V7_TMEM_X32 0
#endif

__device__ __forceinline__ float2 v5_fma_sat_f32x2(float2 p, float2 k, float2 c) {
#if V7_SAT_X2
  float2 out;
  asm("{\n .reg .b64 P,K,C,D;\n mov.b64 P,{%2,%3};\n mov.b64 K,{%4,%5};\n mov.b64 C,{%6,%7};\n"
      " fma.rn.sat.f32x2 D,P,K,C;\n mov.b64 {%0,%1},D;\n}"
      : "=f"(out.x), "=f"(out.y) : "f"(p.x), "f"(p.y), "f"(k.x), "f"(k.y), "f"(c.x), "f"(c.y));
  return out;
#else
  float2 out;
  asm("fma.rn.sat.f32 %0, %1, %2, %3;" : "=f"(out.x) : "f"(p.x), "f"(k.x), "f"(c.x));
  asm("fma.rn.sat.f32 %0, %1, %2, %3;" : "=f"(out.y) : "f"(p.y), "f"(k.y), "f"(c.y));
  return out;
#endif
}
template<int SatPairs>
__device__ __forceinline__ unsigned v5_compare32_impl(
    const RelaxedShared& s, int slot, int u, int kword,
    float threshold, float2 sat_k2, float2 sat_c2) {
#if V6_MAGIC_PRMT
  float2 acc[2];
#else
  unsigned keep = 0;
#endif
#if V7_TMEM_X32
  float xall[32];
  load_tmem<32>(s.tm + u * RelaxedColumns + kword * 32, xall);
  cutlass::arch::fence_view_async_tmem_load();
#endif
  #pragma unroll
  for (int h = 0; h < 2; ++h) {
    const int base = h * 16;
#if V7_TMEM_X32
    float* x = xall + base;
#else
    float x[16];
    load_tmem<16>(s.tm + u * RelaxedColumns + kword * 32 + base, x);
    cutlass::arch::fence_view_async_tmem_load();
#endif
    #pragma unroll
    for (int v = 0; v < 4; ++v) {
      const float4 sc = *reinterpret_cast<const float4*>(&s.scale[slot][kword * 32 + base + 4 * v]);
      const float2 r0 = __fmul2_rn(make_float2(x[4 * v], x[4 * v + 1]), make_float2(sc.x, sc.y));
      const float2 r1 = __fmul2_rn(make_float2(x[4 * v + 2], x[4 * v + 3]), make_float2(sc.z, sc.w));
      x[4 * v] = r0.x; x[4 * v + 1] = r0.y; x[4 * v + 2] = r1.x; x[4 * v + 3] = r1.y;
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      if constexpr (SatPairs > 0) {
        if (i < SatPairs) {
          const float2 b = v5_fma_sat_f32x2(make_float2(x[i], x[8 + i]), sat_k2, sat_c2);
          x[i] = b.x; x[8 + i] = b.y;
        } else {
          asm("set.ge.f32.f32 %0,%0,%1;" : "+f"(x[i]) : "f"(threshold));
          asm("set.ge.f32.f32 %0,%0,%1;" : "+f"(x[8 + i]) : "f"(threshold));
        }
      } else {
        asm("set.ge.f32.f32 %0,%0,%1;" : "+f"(x[i]) : "f"(threshold));
        asm("set.ge.f32.f32 %0,%0,%1;" : "+f"(x[8 + i]) : "f"(threshold));
      }
    }
#if V6_MAGIC_PRMT
    float2 a2 = make_float2(32768.f, 32768.f);  // 2^15 -> after 8x (2*v + bit), exact 2^23 + byte in [2^23, 2^24)
    #pragma unroll
    for (int i = 7; i >= 0; --i)
      a2 = __ffma2_rn(a2, make_float2(2.f, 2.f), make_float2(x[i], x[8 + i]));
    acc[h] = a2;
#else
    float2 a2 = make_float2(0.f, 0.f);
    #pragma unroll
    for (int i = 7; i >= 0; --i)
      a2 = __ffma2_rn(a2, make_float2(2.f, 2.f), make_float2(x[i], x[8 + i]));
    keep |= __float2uint_rz(__fmaf_rn(a2.y, 256.f, a2.x)) << base;
#endif
  }
#if V6_MAGIC_PRMT
  const unsigned lo = __byte_perm(__float_as_uint(acc[0].x), __float_as_uint(acc[0].y), 0x0040);
  const unsigned hi = __byte_perm(__float_as_uint(acc[1].x), __float_as_uint(acc[1].y), 0x0040);
  return __byte_perm(lo, hi, 0x5410);
#else
  return keep;
#endif
}

__device__ __forceinline__ unsigned v5_compare32(
    const RelaxedShared& s, int slot, int u, int kword,
    float threshold, bool warp_sat_ok, float2 sat_k2, float2 sat_c2) {
#if V5_SAT_PAIRS > 0
  if (warp_sat_ok)
    return v5_compare32_impl<V5_SAT_PAIRS>(s, slot, u, kword, threshold, sat_k2, sat_c2);
#endif
  return v5_compare32_impl<0>(s, slot, u, kword, threshold, sat_k2, sat_c2);
}

template<int Routes, bool Accumulate>
__device__ __forceinline__ void consume_interior_v5(
    const RelaxedShared& s, int slot, int u, int kword,
    int logical_first, bool writer, unsigned* row_words,
    float threshold, bool warp_sat_ok, float2 sat_k2, float2 sat_c2, uint64_t pol CNT_ARG) {
  unsigned keep = v5_compare32(s, slot, u, kword, threshold, warp_sat_ok, sat_k2, sat_c2);
  unsigned word = keep;
  if constexpr (Routes == 2) word |= __shfl_xor_sync(0xffffffffu, keep, 1);
  if constexpr (V7_OWNER_STORE && Routes == 1 && !Accumulate) {
    if (writer) {
      int wi = (logical_first - 12288) >> 5;
      v7_st(row_words + wi * 4, word, pol);
      CNT_ADD(__popc(word));
    }
  } else {
    if (writer && word) {
      int wi = (logical_first - 12288) >> 5;
      unsigned* dst = row_words + wi * 4;
      if constexpr (Accumulate) *dst |= word;
      else *dst = word;
      CNT_ADD(__popc(word));
    }
  }
}

template<int Routes, bool Accumulate>
__device__ __forceinline__ void consume_ranged_v5(
    const RelaxedShared& s, int slot, int u, int kword,
    int logical_first, bool writer, unsigned* row_words,
    unsigned identity_bits, unsigned scatter_bits, bool exclusive, bool owner_store, uint64_t pol,
    float threshold, bool warp_sat_ok, float2 sat_k2, float2 sat_c2,
    int begin, int end, int segment_begin, int segment_end,
    int eff_begin, int eff_end CNT_ARG) {
  const int lane = threadIdx.x & 31;
  unsigned keep = v5_compare32(s, slot, u, kword, threshold, warp_sat_ok, sat_k2, sat_c2);
  unsigned word = keep;
  if constexpr (Routes == 2) word |= __shfl_xor_sync(0xffffffffu, keep, 1);
  const int l = max(eff_begin - logical_first, 0);
  const int h = min(eff_end - logical_first, 32);
  const unsigned window = l < h ? (0xffffffffu >> (32 - (h - l))) << l : 0u;
  unsigned identity_word = word & identity_bits & window;
  if (writer) {
    if constexpr (V7_OWNER_STORE && Routes == 1 && !Accumulate) {
      if (owner_store) {
        int wi = (logical_first - 12288) >> 5;
        v7_st(row_words + wi * 4, identity_word, pol);
        CNT_ADD(__popc(identity_word));
      } else if (identity_word) {
        int wi = (logical_first - 12288) >> 5;
        unsigned* dst = row_words + wi * 4;
        if (exclusive) *dst = identity_word;
        else atomicOr(dst, identity_word);
        CNT_ADD(__popc(identity_word));
      }
    } else if (identity_word) {
      int wi = (logical_first - 12288) >> 5;
      unsigned* dst = row_words + wi * 4;
      if (exclusive) {
        if constexpr (Accumulate) *dst |= identity_word;
        else *dst = identity_word;
      } else atomicOr(dst, identity_word);
      CNT_ADD(__popc(identity_word));
    }
  }
  unsigned scattered = writer ? (word & scatter_bits) : 0u;
  if (__any_sync(0xffffffffu, scattered != 0)) {
    const int sl = max(segment_begin - logical_first, 0);
    const int sh = min(segment_end - logical_first, 32);
    scattered &= sl < sh ? (0xffffffffu >> (32 - (sh - sl))) << sl : 0u;
    int lane_physical = s.physical[slot][kword * 32 + lane];
    while (__any_sync(0xffffffffu, scattered != 0)) {
      int bit = max(0, __ffs(scattered) - 1);
      int physical = __shfl_sync(0xffffffffu, lane_physical, bit);
      if (scattered && physical >= begin && physical < end) {
        int wi = (physical - 12288) >> 5;
        atomicOr(row_words + wi * 4, 1u << (physical & 31));
        CNT_ADD(1);
      }
      scattered &= scattered - 1;
    }
  }
}
template<int Routes, bool Accumulate, bool Lookup = false>
__global__ __launch_bounds__(Threads, RelaxedMinBlocks) void relaxed_scan(
    const __grid_constant__ RelaxedArguments a,
    const __grid_constant__ cute::TmaDescriptor mq,
    const __grid_constant__ cute::TmaDescriptor mk,
    const __grid_constant__ cute::TmaDescriptor mk_contiguous) {
  constexpr int Queries = RelaxedColumns / Routes;
  const int t = threadIdx.x, warp = t / 32, lane = t & 31;
  const int partition = blockIdx.x % a.partitions;
  const int group = (blockIdx.x / a.partitions) % (a.padded / Queries);
  const int segment = (blockIdx.x / a.partitions) / (a.padded / Queries);
  const int live = __ldg(a.live);
  const float maximum = __ldg(a.gain);
  const bool bad = live < 12288 || live > a.capacity || live > a.inverse_size ||
    __ldg(reinterpret_cast<const unsigned*>(a.gain) + 1) != 0 ||
    !isfinite(maximum) || maximum < 0 || maximum > FLT_MAX / 33554432.f;
  if (bad) {
    for (int q = group * Queries + t; q < min(a.rows, (group + 1) * Queries); q += Threads)
      atomicOr(a.error + q, 256);
    return;
  }
  extern __shared__ __align__(1024) unsigned char storage[];
  auto& s = *reinterpret_cast<RelaxedShared*>(storage);
  const int packed_first = Routes == 2 ? (segment * a.padded + group * Queries) * 2 :
    (a.route * 4 + segment) * a.padded + group * Queries;
  if (t < RelaxedColumns) {
    s.tau[t] = a.tau[packed_first + t];
#if DSA_COUNT
    s.cnt[t] = 0;
#endif
  }
  if (t < Queries) {
    int q = group * Queries + t;
    s.starts[t] = q < a.rows ? a.starts[q] : 0;
    s.ends[t] = q < a.rows ? a.ends[q] : 0;
  }
  __syncthreads();
  if (warp == 0) {
    int begin = live, stop = 0, all_begin = 0, all_stop = live, all_start = 0, all_end = live;
    const int count_q = min(Queries, a.rows - group * Queries);
    for (int q = lane; q < count_q; q += 32) {
      const int e = s.ends[q], lo = segment * e / 4, hi = (segment + 1) * e / 4;
      begin = min(begin, lo); stop = max(stop, hi);
      all_begin = max(all_begin, lo); all_stop = min(all_stop, hi);
      all_start = max(all_start, s.starts[q]); all_end = min(all_end, e);
    }
    begin = __reduce_min_sync(0xffffffffu, begin); stop = __reduce_max_sync(0xffffffffu, stop);
    all_begin = __reduce_max_sync(0xffffffffu, all_begin); all_stop = __reduce_min_sync(0xffffffffu, all_stop);
    all_start = __reduce_max_sync(0xffffffffu, all_start); all_end = __reduce_min_sync(0xffffffffu, all_end);
    if (lane == 0) {
      int r0 = max(0, min(begin, live)) / 128;
      int r1 = (max(0, min(stop, live)) + 127) / 128;
#if V7_META_PREPASS
      if (a.first_elig_tile != nullptr) r0 = min(max(r0, __ldg(a.first_elig_tile)), r1);
#endif
      s.range[0] = r0; s.range[1] = r1;
      s.common[0] = all_begin; s.common[1] = all_stop;
      s.common[2] = all_start; s.common[3] = all_end;
    }
  }
  __syncthreads();
  if constexpr (V7_OWNER_STORE && Routes == 1 && !Accumulate) {
    if (segment == 3) {
      const int live_words = (live - 12288 + 31) >> 5;
      const int w0 = max(0, 4 * s.range[1] - 384);
      const int q0 = group * (Queries / 4), nq4 = min(Queries / 4, a.rows / 4 - q0);
      uint4* w4 = reinterpret_cast<uint4*>(a.words);
      for (int qd = 0; qd < nq4; ++qd)
        for (int w = w0 + partition * Threads + t; w < live_words; w += a.partitions * Threads)
          w4[int64_t(q0 + qd) * a.nwords + w] = make_uint4(0u, 0u, 0u, 0u);
    }
  }
  const int tiles = s.range[1] - s.range[0];
  const int first = s.range[0] + tiles * partition / a.partitions;
  const int count = tiles * (partition + 1) / a.partitions - tiles * partition / a.partitions;
  if (count <= 0) return;
#if V6_ALT_WG
  constexpr int EmptyArrivals = V5_WARP_BARRIER ? 4 : 128;
#else
  constexpr int EmptyArrivals = V5_WARP_BARRIER ? (Consumers * 4) : (Consumers * 128);
#endif
  if (warp == ProdWarp && lane == 0) {
    s.full_q.init(1);
    for (int j = 0; j < Ring; ++j) { s.full_k[j].init(32); s.empty_k[j].init(EmptyArrivals); }
    cutlass::arch::fence_barrier_init();
  }
  if (warp == MmaWarp) {
    if (cute::elect_one_sync()) {
      for (int j = 0; j < 2; ++j) { s.full_mma[j].init(1); s.empty_mma[j].init(EmptyArrivals); }
      cutlass::arch::fence_barrier_init();
    }
    cute::TMEM::Allocator1Sm().allocate(2 * RelaxedColumns, &s.tm);
    cute::TMEM::Allocator1Sm().release_allocation_lock();
  }
  asm volatile("fence.proxy.async.shared::cta;":::"memory");
  __syncthreads();
  if (warp == ProdWarp) {
    if (lane == 0) {
      deep_gemm::tma::copy<128, RelaxedColumns, 128>(&mq, &s.full_q, s.fine, 0, packed_first);
      s.full_q.arrive_and_expect_tx(RelaxedColumns * 128);
    }
#if V5_PROD_META
    const int c0 = s.common[0], c1 = s.common[1], c2 = s.common[2], c3 = s.common[3];
    const int ql = lane & 7;
#endif
#if V7_META_PREPASS
    if (Lookup || (a.kmeta != nullptr && a.phys32 != nullptr)) {
      const int cmlo = max(c0, c2), cmhi = min(c1, c3);
      int4 cur, nxt; float4 cspec, nspec; uint4 ckm, nkm;
      auto fetch_p = [&](int b, int4& ph, float4& spec, uint4& km) {
        const int tile = first + b, lf = tile * 128 + lane * 4;
        km = __ldg(a.kmeta + tile * 4 + (lane >> 3));
        if constexpr (Lookup) {
          // Read each four-key tuple in two coalesced transactions. The
          // high halves are the original FP32 bits, not converted scales.
          if (lf + 3 < live) {
            const uint4* src = reinterpret_cast<const uint4*>(a.inverse + lf);
            const uint4 x = __ldg(src), y = __ldg(src + 1);
            ph = make_int4(x.x, x.z, y.x, y.z);
            spec = make_float4(__uint_as_float(x.y), __uint_as_float(x.w),
                               __uint_as_float(y.y), __uint_as_float(y.w));
          } else {
            ph = __ldg(reinterpret_cast<const int4*>(a.phys32) + tile * 32 + lane);
            spec = make_float4(lf < live ? a.scale[ph.x] : 0.f,
                               lf + 1 < live ? a.scale[ph.y] : 0.f,
                               lf + 2 < live ? a.scale[ph.z] : 0.f, 0.f);
          }
        } else {
          ph = __ldg(reinterpret_cast<const int4*>(a.phys32) + tile * 32 + lane);
          spec = (lf + 3 < live) ? __ldg(reinterpret_cast<const float4*>(a.scale + lf)) : make_float4(0.f, 0.f, 0.f, 0.f);
        }
      };
      fetch_p(0, cur, cspec, ckm);
      for (int b = 0; b < count; ++b) {
        const int slot = b % Ring;
        if (b + 1 < count) fetch_p(b + 1, nxt, nspec, nkm);
        const int logical_first = (first + b) * 128 + lane * 4;
        const int lfk = (first + b) * 128 + (lane >> 3) * 32;
        const bool contiguous = (ckm.w != 0u), id_all = (ckm.x == 0xffffffffu);
        const unsigned flags = ((id_all && lfk >= cmlo && lfk + 32 <= cmhi) ? 1u : 0u)
                             | (ckm.z == 0xffffffffu ? 2u : 0u)
                             | (ckm.z != 0u ? 4u : 0u)
                             | (id_all ? 8u : 0u);
        float4 scales;
        if (Lookup || contiguous) scales = cspec;
        else {
          scales.x = logical_first < live ? a.scale[cur.x] : 0.f;
          scales.y = logical_first + 1 < live ? a.scale[cur.y] : 0.f;
          scales.z = logical_first + 2 < live ? a.scale[cur.z] : 0.f;
          scales.w = logical_first + 3 < live ? a.scale[cur.w] : 0.f;
        }
        logical_wait(s.empty_k[slot], ((b / Ring) & 1) ^ 1);
        *reinterpret_cast<float4*>(&s.scale[slot][lane * 4]) = scales;
        if (!contiguous) *reinterpret_cast<int4*>(&s.physical[slot][lane * 4]) = cur;
        if (ql == 0) s.meta[slot][lane >> 3] = make_uint4(ckm.x, ckm.y, flags, 0u);
        if (contiguous) {
          if (lane == 0)
            deep_gemm::tma::copy<128, 128, 128>(&mk_contiguous, &s.full_k[slot], s.key[slot], 0, (first + b) * 128);
          s.full_k[slot].arrive_and_expect_tx(lane == 0 ? 128 * 128 : 0);
        } else {
          uint32_t dst = uint32_t(__cvta_generic_to_shared(s.key[slot] + lane * 4 * 128));
          uint32_t bar = uint32_t(__cvta_generic_to_shared(&s.full_k[slot]));
          uint64_t hint = static_cast<uint64_t>(cute::TMA::CacheHintSm100::EVICT_NORMAL);
          asm volatile(
            "cp.async.bulk.tensor.2d.shared::cluster.global.tile::gather4.mbarrier::complete_tx::bytes.L2::cache_hint "
            "[%0], [%1, {%3,%4,%5,%6,%7}], [%2], %8;"
            ::"r"(dst),"l"(reinterpret_cast<uint64_t>(&mk)),"r"(bar),"r"(0),
              "r"(cur.x),"r"(cur.y),"r"(cur.z),"r"(cur.w),"l"(hint):"memory");
          s.full_k[slot].arrive_and_expect_tx(4 * 128);
        }
        cur = nxt; cspec = nspec; ckm = nkm;
      }
    } else
#endif
    {
    int cur[4], nxt[4]; float4 cspec, nspec;
    auto fetch = [&](int b, int (&phys)[4], float4& spec) {
      const int lf = (first + b) * 128 + lane * 4;
      if (lf + 3 < live) {
        longlong2 lo = __ldg(reinterpret_cast<const longlong2*>(a.inverse + lf));
        longlong2 hi = __ldg(reinterpret_cast<const longlong2*>(a.inverse + lf + 2));
        spec = __ldg(reinterpret_cast<const float4*>(a.scale + lf));
        phys[0] = int(lo.x); phys[1] = int(lo.y); phys[2] = int(hi.x); phys[3] = int(hi.y);
      } else {
        #pragma unroll
        for (int j = 0; j < 4; ++j) phys[j] = lf + j < live ? int(a.inverse[lf + j]) : a.capacity;
        spec = make_float4(0.f, 0.f, 0.f, 0.f);
      }
    };
    fetch(0, cur, cspec);
    for (int b = 0; b < count; ++b) {
      int slot = b % Ring;
      if (b + 1 < count) fetch(b + 1, nxt, nspec);
      const int logical_first = (first + b) * 128 + lane * 4;
      bool contiguous = true;
#if V5_PROD_META
      unsigned id4 = 0, sc4 = 0, el4 = 0, cm4 = 0;
#endif
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        int logical = logical_first + j;
        int p = cur[j];
        contiguous &= (p == logical || p < 12288) && logical < live;
#if V5_PROD_META
        unsigned bit = 1u << j;
        if (p == logical) id4 |= bit;
        else if (p >= 12288) sc4 |= bit;
        if (logical < live && p >= 12288) el4 |= bit;
        if (logical >= c0 && logical < c1 && p >= c2 && p < c3) cm4 |= bit;
#endif
      }
      contiguous = __all_sync(0xffffffffu, contiguous);
#if V5_PROD_META
      unsigned id = id4 << (ql * 4), sc = sc4 << (ql * 4), el = el4 << (ql * 4), cm = cm4 << (ql * 4);
      #pragma unroll
      for (int d = 1; d <= 4; d <<= 1) {
        id |= __shfl_xor_sync(0xffffffffu, id, d);
        sc |= __shfl_xor_sync(0xffffffffu, sc, d);
        el |= __shfl_xor_sync(0xffffffffu, el, d);
        cm |= __shfl_xor_sync(0xffffffffu, cm, d);
      }
      unsigned flags = ((id == 0xffffffffu && cm == 0xffffffffu) ? 1u : 0u)
                     | (el == 0xffffffffu ? 2u : 0u)
                     | (el != 0u ? 4u : 0u)
                     | (id == 0xffffffffu ? 8u : 0u);
#endif
      float4 scales;
      if (contiguous) scales = cspec;
      else {
        scales.x = logical_first < live ? a.scale[cur[0]] : 0.f;
        scales.y = logical_first + 1 < live ? a.scale[cur[1]] : 0.f;
        scales.z = logical_first + 2 < live ? a.scale[cur[2]] : 0.f;
        scales.w = logical_first + 3 < live ? a.scale[cur[3]] : 0.f;
      }
      logical_wait(s.empty_k[slot], ((b / Ring) & 1) ^ 1);
      *reinterpret_cast<float4*>(&s.scale[slot][lane * 4]) = scales;
      *reinterpret_cast<int4*>(&s.physical[slot][lane * 4]) = make_int4(cur[0], cur[1], cur[2], cur[3]);
#if V5_PROD_META
      if (ql == 0) s.meta[slot][lane >> 3] = make_uint4(id, sc, flags, 0u);
#endif
      if (contiguous) {
        if (lane == 0)
          deep_gemm::tma::copy<128, 128, 128>(&mk_contiguous, &s.full_k[slot], s.key[slot], 0, (first + b) * 128);
        s.full_k[slot].arrive_and_expect_tx(lane == 0 ? 128 * 128 : 0);
      } else {
        uint32_t dst = uint32_t(__cvta_generic_to_shared(s.key[slot] + lane * 4 * 128));
        uint32_t bar = uint32_t(__cvta_generic_to_shared(&s.full_k[slot]));
        uint64_t hint = static_cast<uint64_t>(cute::TMA::CacheHintSm100::EVICT_NORMAL);
        asm volatile(
          "cp.async.bulk.tensor.2d.shared::cluster.global.tile::gather4.mbarrier::complete_tx::bytes.L2::cache_hint "
          "[%0], [%1, {%3,%4,%5,%6,%7}], [%2], %8;"
          ::"r"(dst),"l"(reinterpret_cast<uint64_t>(&mk)),"r"(bar),"r"(0),
            "r"(cur[0]),"r"(cur[1]),"r"(cur[2]),"r"(cur[3]),"l"(hint):"memory");
        s.full_k[slot].arrive_and_expect_tx(4 * 128);
      }
      #pragma unroll
      for (int j = 0; j < 4; ++j) cur[j] = nxt[j];
      cspec = nspec;
    }
    }
  } else if (warp == MmaWarp) {
    auto instruction = cute::UMMA::make_instr_desc<cutlass::float_e4m3_t, cutlass::float_e4m3_t, float,
      128, RelaxedColumns, cute::UMMA::Major::K, cute::UMMA::Major::K>();
    auto descriptor = cute::UMMA::make_runtime_instr_desc(instruction);
    logical_wait(s.full_q, 0);
    for (int b = 0; b < count; ++b) {
      int slot = b % Ring, u = b & 1;
      logical_wait(s.full_k[slot], (b / Ring) & 1);
      logical_wait(s.empty_mma[u], ((b / 2) & 1) ^ 1);
      deep_gemm::ptx::tcgen05_after_thread_sync();
      #pragma unroll
      for (int k = 0; k < 4; ++k) {
        auto ad = deep_gemm::mma::sm100::make_umma_desc<cute::UMMA::Major::K, 0, 128, 128>(
          reinterpret_cast<cutlass::float_e4m3_t*>(s.fine), 0, k * 32);
        auto bd = deep_gemm::mma::sm100::make_umma_desc<cute::UMMA::Major::K, 0, 128, 128>(
          reinterpret_cast<cutlass::float_e4m3_t*>(s.key[slot]), 0, k * 32);
        cute::SM100_MMA_F8F6F4_SS::fma(ad, bd, s.tm + u * RelaxedColumns, k, descriptor);
      }
      cutlass::arch::umma_arrive(reinterpret_cast<uint64_t*>(&s.full_mma[u]));
    }
  } else if (warp < ProdWarp) {
    const int wg = t / 128, qr = t % 128;
    const int query = group * Queries + qr / Routes;
    const float threshold = s.tau[qr];
    const int begin = s.starts[qr / Routes], end = s.ends[qr / Routes];
    const int segment_begin = segment * end / 4;
    const int segment_end = (segment + 1) * end / 4;
    const int eff_begin = max(max(begin, segment_begin), 12288);
    const int eff_end = min(end, segment_end);
    const bool writer = (Routes == 1 || (lane & 1) == 0) && query < a.rows;
    unsigned* const row_words = a.words + int64_t(query / 4) * a.nwords * 4 + (query & 3);
    const uint64_t pol = v7_policy();
    float sat_k = 0.f, sat_c = 0.f;
    const bool sat_ok = v5_make_sat_params(threshold, sat_k, sat_c);
    const bool warp_sat_ok = __all_sync(0xffffffffu, sat_ok);
    const float2 sat_k2 = make_float2(sat_k, sat_k), sat_c2 = make_float2(sat_c, sat_c);
#if !V5_PROD_META
    const int c0 = s.common[0], c1 = s.common[1], c2 = s.common[2], c3 = s.common[3];
#endif
#if DSA_COUNT
    int my_cnt = 0;
#endif
    logical_wait(s.full_q, 0);
#if V6_ALT_WG
    for (int b = wg; b < count; b += 2) {
      const int slot = b % Ring, u = wg;
      logical_wait(s.full_k[slot], (b / Ring) & 1);
      const unsigned any = (s.meta[slot][0].z | s.meta[slot][1].z |
                            s.meta[slot][2].z | s.meta[slot][3].z) & 4u;
      logical_wait(s.full_mma[u], (b >> 1) & 1);
      if (any) {
        deep_gemm::ptx::tcgen05_after_thread_sync();
        #pragma unroll 1
        for (int kword = 0; kword < 4; ++kword) {
          const uint4 m = s.meta[slot][kword];
          const int logical_first = (first + b) * 128 + kword * 32;
          const bool owner_w = (segment_begin <= logical_first) && (logical_first + 32 <= segment_end || segment == 3);
          if ((m.z & 3u) == 3u) {
            consume_interior_v5<Routes, Accumulate>(s, slot, u, kword, logical_first,
                writer, row_words, threshold, warp_sat_ok, sat_k2, sat_c2, pol CNT_PASS);
          } else if (m.z & 4u) {
            consume_ranged_v5<Routes, Accumulate>(s, slot, u, kword, logical_first,
                writer, row_words, m.x, m.y, (m.z & 1u) != 0u, ((m.z & 10u) == 10u) && owner_w, pol,
                threshold, warp_sat_ok, sat_k2, sat_c2,
                begin, end, segment_begin, segment_end, eff_begin, eff_end CNT_PASS);
          }
        }
      }
      deep_gemm::ptx::tcgen05_before_thread_sync();
#if V5_WARP_BARRIER
      __syncwarp();
      if (lane == 0) {
        s.empty_mma[u].arrive();
        s.empty_k[slot].arrive();
      }
#else
      s.empty_mma[u].arrive();
      s.empty_k[slot].arrive();
#endif
    }
#else
    for (int b = 0; b < count; ++b) {
      int slot = b % Ring, u = b & 1;
      logical_wait(s.full_k[slot], (b / Ring) & 1);
#if V5_PROD_META
      uint4 metas[WordsPerWG];
      bool any_work = false;
      #pragma unroll
      for (int kw = 0; kw < WordsPerWG; ++kw) {
        metas[kw] = s.meta[slot][wg * WordsPerWG + kw];
        if (metas[kw].z & 4u) any_work = true;
      }
      logical_wait(s.full_mma[u], (b / 2) & 1);
      if (any_work) {
        deep_gemm::ptx::tcgen05_after_thread_sync();
        #pragma unroll
        for (int kw = 0; kw < WordsPerWG; ++kw) {
          const int kword = wg * WordsPerWG + kw;
          const int logical_first = (first + b) * 128 + kword * 32;
          const unsigned flags = metas[kw].z;
          const bool owner_w = (segment_begin <= logical_first) && (logical_first + 32 <= segment_end || segment == 3);
          if ((flags & 3u) == 3u) {
            consume_interior_v5<Routes, Accumulate>(s, slot, u, kword, logical_first,
                writer, row_words, threshold, warp_sat_ok, sat_k2, sat_c2, pol CNT_PASS);
          } else if (flags & 4u) {
            consume_ranged_v5<Routes, Accumulate>(s, slot, u, kword, logical_first,
                writer, row_words, metas[kw].x, metas[kw].y, (flags & 1u) != 0u, ((flags & 10u) == 10u) && owner_w, pol,
                threshold, warp_sat_ok, sat_k2, sat_c2,
                begin, end, segment_begin, segment_end, eff_begin, eff_end CNT_PASS);
          }
        }
      }
#else
      logical_wait(s.full_mma[u], (b / 2) & 1);
      deep_gemm::ptx::tcgen05_after_thread_sync();
      #pragma unroll
      for (int kw = 0; kw < WordsPerWG; ++kw) {
        const int kword = wg * WordsPerWG + kw;
        const int logical_first = (first + b) * 128 + kword * 32;
        const int logical = logical_first + lane;
        const int lp = s.physical[slot][kword * 32 + lane];
        const bool eligible = logical < live && lp >= 12288;
        const bool common = logical >= c0 && logical < c1 && lp >= c2 && lp < c3;
        const bool common_warp = __all_sync(0xffffffffu, common);
        const unsigned identity_bits = __ballot_sync(0xffffffffu, lp == logical);
        const unsigned scatter_bits = __ballot_sync(0xffffffffu, lp != logical && lp >= 12288);
        const bool exclusive = identity_bits == 0xffffffffu && common_warp;
        const bool owner_w = (segment_begin <= logical_first) && (logical_first + 32 <= segment_end || segment == 3);
        const bool pure_w = (identity_bits == 0xffffffffu) && __all_sync(0xffffffffu, eligible);
        if (exclusive && __all_sync(0xffffffffu, eligible)) {
          consume_interior_v5<Routes, Accumulate>(s, slot, u, kword, logical_first,
              writer, row_words, threshold, warp_sat_ok, sat_k2, sat_c2, pol CNT_PASS);
        } else if (__any_sync(0xffffffffu, eligible)) {
          consume_ranged_v5<Routes, Accumulate>(s, slot, u, kword, logical_first,
              writer, row_words, identity_bits, scatter_bits, exclusive, pure_w && owner_w, pol,
              threshold, warp_sat_ok, sat_k2, sat_c2,
              begin, end, segment_begin, segment_end, eff_begin, eff_end CNT_PASS);
        }
      }
#endif
      deep_gemm::ptx::tcgen05_before_thread_sync();
#if V5_WARP_BARRIER
      __syncwarp();
      if (lane == 0) {
        s.empty_mma[u].arrive();
        s.empty_k[slot].arrive();
      }
#else
      s.empty_mma[u].arrive();
      s.empty_k[slot].arrive();
#endif
    }
#endif
#if DSA_COUNT
    if (my_cnt) atomicAdd(&s.cnt[qr / Routes], my_cnt);
#endif
  }
  __syncthreads();
  if (warp == MmaWarp) cute::TMEM::Allocator1Sm().free(s.tm, 2 * RelaxedColumns);
#if DSA_COUNT
  if (a.attempted != nullptr && t < Queries) {
    const int q = group * Queries + t;
    if (q < a.rows && s.cnt[t] != 0) atomicAdd(a.attempted + q, s.cnt[t]);
  }
#endif
}
#ifndef V5_COUNT_ONLY
#define V5_COUNT_ONLY 0
#endif
#if !V5_COUNT_ONLY
void emit_relaxed(torch::Tensor packed, torch::Tensor tau,
    torch::Tensor k, torch::Tensor scale, torch::Tensor inverse, torch::Tensor starts,
    torch::Tensor ends, torch::Tensor live, torch::Tensor gain, torch::Tensor words,
    torch::Tensor error, int partitions, int mode) {
  const int rows = starts.numel(), capacity = k.size(0), padded = (rows + 127) / 128 * 128;
  TORCH_CHECK(rows > 0 && rows % 8 == 0 && capacity >= 12288 && capacity <= 1048576, "Native query/key extent");
  TORCH_CHECK(partitions > 0 && partitions <= 64 && mode >= 0 && mode <= 4, "Explicit scan schedule");
  TORCH_CHECK(packed.scalar_type() == torch::kUInt8 && packed.numel() == int64_t(padded) * 8 * 128, "Relaxed proxy reservation");
  TORCH_CHECK(tau.scalar_type() == torch::kFloat32 && tau.numel() == padded * 8, "Relaxed thresholds");
  TORCH_CHECK(k.scalar_type() == torch::kUInt8 && k.dim() == 2 && k.size(1) == 128, "FP8 K byte rows");
  TORCH_CHECK(scale.scalar_type() == torch::kFloat32 && scale.numel() >= capacity, "K scales");
  TORCH_CHECK(inverse.scalar_type() == torch::kInt64 && inverse.numel() >= 12288 && inverse.numel() <= capacity, "Inverse HOT permutation");
  TORCH_CHECK(words.scalar_type() == torch::kInt32 && words.dim() == 3 && words.size(0) == rows / 4 &&
    words.size(1) == (capacity - 12288 + 31) / 32 && words.size(2) == 4, "Original bitmap layout");
  for (const auto& t : {starts, ends, error}) TORCH_CHECK(t.scalar_type() == torch::kInt32 && t.numel() >= rows, "Query metadata");
  TORCH_CHECK(live.scalar_type() == torch::kInt32 && live.numel() == 1 && gain.scalar_type() == torch::kFloat32 && gain.numel() >= 3, "Live key health");
  for (const auto& t : {packed, tau, k, scale, inverse, starts, ends, live, gain, words, error})
    TORCH_CHECK(t.is_cuda() && t.device() == k.device() && t.is_contiguous(), "Owned contiguous same-device tensors");
  c10::cuda::CUDAGuard guard(k.device());
  auto mq = dosa_next_h4_make_map(packed.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_UINT8,
    {128, (cuuint64_t)padded * 8}, {128}, {128, RelaxedColumns}, CU_TENSOR_MAP_SWIZZLE_128B);
  auto mk = dosa_next_h4_make_map(k.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_UINT8,
    {128, (cuuint64_t)capacity}, {128}, {128, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
  auto mk_contiguous = dosa_next_h4_make_map(k.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_UINT8,
    {128, (cuuint64_t)capacity}, {128}, {128, 128}, CU_TENSOR_MAP_SWIZZLE_128B);
  RelaxedArguments a{tau.data_ptr<float>(), gain.data_ptr<float>(), scale.data_ptr<float>(),
    starts.data_ptr<int>(), ends.data_ptr<int>(), live.data_ptr<int>(), inverse.data_ptr<int64_t>(),
    reinterpret_cast<unsigned*>(words.data_ptr<int>()), error.data_ptr<int>(), rows, padded, capacity,
    int(words.size(1)), partitions, int(inverse.numel()), 0, nullptr, nullptr, nullptr, nullptr};
  auto stream = at::cuda::getCurrentCUDAStream();
  if (mode == 0) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(relaxed_scan<2, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(RelaxedShared)));
    relaxed_scan<2, false><<<4 * (padded / 64) * partitions, Threads, sizeof(RelaxedShared), stream>>>(a, mq, mk, mk_contiguous);
  } else if (mode == 4) {
    a.route = 1;
    C10_CUDA_CHECK(cudaFuncSetAttribute(relaxed_scan<1, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(RelaxedShared)));
    relaxed_scan<1, true><<<4 * (padded / 128) * partitions, Threads, sizeof(RelaxedShared), stream>>>(a, mq, mk, mk_contiguous);
  } else {
    C10_CUDA_CHECK(cudaFuncSetAttribute(relaxed_scan<1, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(RelaxedShared)));
    if (mode == 3) a.route = 1;
    relaxed_scan<1, false><<<4 * (padded / 128) * partitions, Threads, sizeof(RelaxedShared), stream>>>(a, mq, mk, mk_contiguous);
    if (mode == 1) {
      a.route = 1;
      C10_CUDA_CHECK(cudaFuncSetAttribute(relaxed_scan<1, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(RelaxedShared)));
      relaxed_scan<1, true><<<4 * (padded / 128) * partitions, Threads, sizeof(RelaxedShared), stream>>>(a, mq, mk, mk_contiguous);
    }
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
#endif

#if DSA_COUNT
void emit_relaxed_count(torch::Tensor packed, torch::Tensor tau,
    torch::Tensor k, torch::Tensor scale, torch::Tensor inverse, torch::Tensor starts,
    torch::Tensor ends, torch::Tensor live, torch::Tensor gain, torch::Tensor words,
    torch::Tensor error, int partitions, int mode, torch::Tensor attempted) {
  TORCH_CHECK(mode == 2, "counted scan supports the single-route mode 2 only");
  const int rows = starts.numel(), capacity = k.size(0), padded = (rows + 127) / 128 * 128;
  TORCH_CHECK(rows > 0 && rows % 8 == 0 && capacity >= 12288 && capacity <= 1048576, "Native query/key extent");
  TORCH_CHECK(partitions > 0 && partitions <= 64, "Explicit scan schedule");
  TORCH_CHECK(packed.scalar_type() == torch::kUInt8 && packed.numel() == int64_t(padded) * 8 * 128, "Relaxed proxy reservation");
  TORCH_CHECK(tau.scalar_type() == torch::kFloat32 && tau.numel() == padded * 8, "Relaxed thresholds");
  TORCH_CHECK(k.scalar_type() == torch::kUInt8 && k.dim() == 2 && k.size(1) == 128, "FP8 K byte rows");
  TORCH_CHECK(scale.scalar_type() == torch::kFloat32 && scale.numel() >= capacity, "K scales");
  TORCH_CHECK(inverse.scalar_type() == torch::kInt64 && inverse.numel() >= 12288 && inverse.numel() <= capacity, "Inverse HOT permutation");
  TORCH_CHECK(words.scalar_type() == torch::kInt32 && words.dim() == 3 && words.size(0) == rows / 4 &&
    words.size(1) == (capacity - 12288 + 31) / 32 && words.size(2) == 4, "Original bitmap layout");
  for (const auto& t : {starts, ends, error}) TORCH_CHECK(t.scalar_type() == torch::kInt32 && t.numel() >= rows, "Query metadata");
  TORCH_CHECK(attempted.scalar_type() == torch::kInt32 && attempted.numel() == rows, "attempted per query");
  TORCH_CHECK(live.scalar_type() == torch::kInt32 && live.numel() == 1 && gain.scalar_type() == torch::kFloat32 && gain.numel() >= 3, "Live key health");
  for (const auto& t : {packed, tau, k, scale, inverse, starts, ends, live, gain, words, error, attempted})
    TORCH_CHECK(t.is_cuda() && t.device() == k.device() && t.is_contiguous(), "Owned contiguous same-device tensors");
  c10::cuda::CUDAGuard guard(k.device());
  auto mq = dosa_next_h4_make_map(packed.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_UINT8,
    {128, (cuuint64_t)padded * 8}, {128}, {128, RelaxedColumns}, CU_TENSOR_MAP_SWIZZLE_128B);
  auto mk = dosa_next_h4_make_map(k.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_UINT8,
    {128, (cuuint64_t)capacity}, {128}, {128, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
  auto mk_contiguous = dosa_next_h4_make_map(k.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_UINT8,
    {128, (cuuint64_t)capacity}, {128}, {128, 128}, CU_TENSOR_MAP_SWIZZLE_128B);
  RelaxedArguments a{tau.data_ptr<float>(), gain.data_ptr<float>(), scale.data_ptr<float>(),
    starts.data_ptr<int>(), ends.data_ptr<int>(), live.data_ptr<int>(), inverse.data_ptr<int64_t>(),
    reinterpret_cast<unsigned*>(words.data_ptr<int>()), error.data_ptr<int>(), rows, padded, capacity,
    int(words.size(1)), partitions, int(inverse.numel()), 0, attempted.data_ptr<int>(), nullptr, nullptr, nullptr};
  auto stream = at::cuda::getCurrentCUDAStream();
  C10_CUDA_CHECK(cudaFuncSetAttribute(relaxed_scan<1, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(RelaxedShared)));
  relaxed_scan<1, false><<<4 * (padded / 128) * partitions, Threads, sizeof(RelaxedShared), stream>>>(a, mq, mk, mk_contiguous);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template<bool Lookup>
void emit_relaxed_count_v7(torch::Tensor packed, torch::Tensor tau,
    torch::Tensor k, torch::Tensor scale, torch::Tensor inverse, torch::Tensor starts,
    torch::Tensor ends, torch::Tensor live, torch::Tensor gain, torch::Tensor words,
    torch::Tensor error, int partitions, int mode, torch::Tensor attempted,
    torch::Tensor phys32, torch::Tensor kmeta, torch::Tensor first_elig_tile) {
  TORCH_CHECK(mode == 2, "counted scan v7 supports mode 2 only");
  const int rows = starts.numel(), capacity = k.size(0), padded = (rows + 127) / 128 * 128;
  if constexpr (Lookup)
    TORCH_CHECK(inverse.numel() == capacity && (reinterpret_cast<uintptr_t>(inverse.data_ptr()) & 15u) == 0,
                "paired physical ID and scale table must have one aligned entry per key");
  TORCH_CHECK(rows > 0 && rows % 8 == 0 && capacity >= 12288 && capacity <= 1048576, "Native query/key extent");
  TORCH_CHECK(partitions > 0 && partitions <= 64, "Explicit scan schedule");
  TORCH_CHECK(packed.scalar_type() == torch::kUInt8 && packed.numel() == int64_t(padded) * 8 * 128, "Relaxed proxy reservation");
  TORCH_CHECK(tau.scalar_type() == torch::kFloat32 && tau.numel() == padded * 8, "Relaxed thresholds");
  TORCH_CHECK(k.scalar_type() == torch::kUInt8 && k.dim() == 2 && k.size(1) == 128, "FP8 K byte rows");
  TORCH_CHECK(scale.scalar_type() == torch::kFloat32 && scale.numel() >= capacity, "K scales");
  TORCH_CHECK(inverse.scalar_type() == torch::kInt64 && inverse.numel() >= 12288 && inverse.numel() <= capacity, "Inverse HOT permutation");
  TORCH_CHECK(words.scalar_type() == torch::kInt32 && words.dim() == 3 && words.size(0) == rows / 4 &&
    words.size(1) == (capacity - 12288 + 31) / 32 && words.size(2) == 4, "Original bitmap layout");
  for (const auto& t : {starts, ends, error}) TORCH_CHECK(t.scalar_type() == torch::kInt32 && t.numel() >= rows, "Query metadata");
  TORCH_CHECK(attempted.scalar_type() == torch::kInt32 && attempted.numel() == rows, "attempted per query");
  TORCH_CHECK(live.scalar_type() == torch::kInt32 && live.numel() == 1 && gain.scalar_type() == torch::kFloat32 && gain.numel() >= 3, "Live key health");
  // v7 per-tile metadata: phys32 holds one int4 per tile lane, kmeta one uint4 per tile/quad.
  TORCH_CHECK(phys32.scalar_type() == torch::kInt32 && phys32.numel() >= int64_t((capacity + 127) / 128) * 128, "v7 tile phys table");
  TORCH_CHECK(kmeta.scalar_type() == torch::kInt32 && kmeta.dim() == 2 && kmeta.size(0) >= int64_t((capacity + 127) / 128) * 4 &&
    kmeta.size(1) == 4, "v7 tile key metadata");
  TORCH_CHECK(first_elig_tile.scalar_type() == torch::kInt32 && first_elig_tile.numel() == 1, "v7 first eligible tile");
  for (const auto& t : {packed, tau, k, scale, inverse, starts, ends, live, gain, words, error, attempted, phys32, kmeta, first_elig_tile})
    TORCH_CHECK(t.is_cuda() && t.device() == k.device() && t.is_contiguous(), "Owned contiguous same-device tensors");
  c10::cuda::CUDAGuard guard(k.device());
  auto mq = dosa_next_h4_make_map(packed.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_UINT8,
    {128, (cuuint64_t)padded * 8}, {128}, {128, RelaxedColumns}, CU_TENSOR_MAP_SWIZZLE_128B);
  auto mk = dosa_next_h4_make_map(k.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_UINT8,
    {128, (cuuint64_t)capacity}, {128}, {128, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
  auto mk_contiguous = dosa_next_h4_make_map(k.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_UINT8,
    {128, (cuuint64_t)capacity}, {128}, {128, 128}, CU_TENSOR_MAP_SWIZZLE_128B);
  RelaxedArguments a{tau.data_ptr<float>(), gain.data_ptr<float>(), scale.data_ptr<float>(),
    starts.data_ptr<int>(), ends.data_ptr<int>(), live.data_ptr<int>(), inverse.data_ptr<int64_t>(),
    reinterpret_cast<unsigned*>(words.data_ptr<int>()), error.data_ptr<int>(), rows, padded, capacity,
    int(words.size(1)), partitions, int(inverse.numel()), 0, attempted.data_ptr<int>(),
    phys32.data_ptr<int>(), reinterpret_cast<const uint4*>(kmeta.data_ptr<int>()), first_elig_tile.data_ptr<int>()};
  auto stream = at::cuda::getCurrentCUDAStream();
  static bool attr_set[16] = {false};
  int dev = k.device().index();
  if (dev >= 0 && dev < 16 && !attr_set[dev]) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(relaxed_scan<1, false, Lookup>, cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(RelaxedShared)));
    attr_set[dev] = true;
  }
  relaxed_scan<1, false, Lookup><<<4 * (padded / 128) * partitions, Threads, sizeof(RelaxedShared), stream>>>(a, mq, mk, mk_contiguous);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
#endif
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
#if !V5_COUNT_ONLY
  m.def("emit_relaxed", &astra_threshold::emit_relaxed);
#endif
#if DSA_COUNT
  m.def("emit_relaxed_count", &astra_threshold::emit_relaxed_count);
  m.def("emit_relaxed_count_v7", &astra_threshold::emit_relaxed_count_v7<false>);
  m.def("emit_relaxed_lookup_v7", &astra_threshold::emit_relaxed_count_v7<true>);
#endif
}
