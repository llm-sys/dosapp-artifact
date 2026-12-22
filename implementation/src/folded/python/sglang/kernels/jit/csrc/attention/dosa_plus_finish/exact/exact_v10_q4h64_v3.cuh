#pragma once
// Q4 exact rescoring. One persistent CTA per SM (704 threads).
// Each 128-key FP8 MMA has 4 * Heads output columns. Two TMEM buffers
// alternate between even tiles (warps 0..7) and odd tiles (warps 8..15).
//                 warp w: TMEM lane quarter (w & 3) -> candidates 32*(w&3)+lane, query pair jh = (w >> 2) & 1
//   warps 16..19  producer: ID validation, scale copy and K gather, per-job Q + meta (thread pc = candidate)
//   warp  20      MMA issuer (lane 0): issue_h32_mma<128,kAccCols> into buffer p&1, q_free commit at chunk end
//   warp  21      claimer: cursor, failed/active_pairs (+flag_group<2>), page entries, raw-ID FIFO ring
//
// Synchronization = deterministic FIFO rings only. Every wait/arrive is a pure function of the per-CTA
// tile counter p, the job/chunk counter J, or the raw-ring counter r; no speculative test_wait, no named
// barriers, no variable-length flush. Producers never hold deferred arrivals: K rows / scale / Q are
// completed by cp.async.mbarrier.arrive.noinc (the hardware arrives when the copies land), so no wait of
// any role depends on work another role still has to "release". See out_v5b/README.md for the parity table.
//
// Exactness: candidate predicates, visibility, FP32 reduction order (h ascending, same FFMA2 pairing,
// fadd2 -> fadd -> *0.5 -> *scale), Record5 encoding, error bits and per-warp record reservation are
// exact_v10_q4h64's. Jobs longer than 32 packets are split by the claimer into <=32-packet chunks with
// identical per-candidate predicates (v10 assumes <= 32 and would overflow).
#include "../live_nk/paged_score_access_live.cuh"
#include <mutex>
#include <type_traits>

namespace exact_v10_q4h64_v3 {
using namespace live_record5_completion;
using Barrier = cutlass::arch::ClusterTransactionBarrier;

constexpr int kConsumerWarps = 16;
constexpr int kGroupWarps = 8;
constexpr int kProducerWarps = 4;
constexpr int kProducerThreads = 32 * kProducerWarps;
constexpr int kMmaWarp = kConsumerWarps + kProducerWarps;  // 20
constexpr int kClaimWarp = kMmaWarp + 1;                   // 21
constexpr int kThreads = 32 * (kClaimWarp + 1);            // 704
constexpr int kQSlots = 3;      // Q (32 KB) ring: job J reuses the slot of job J-3
constexpr int kMeta = 8;        // job-meta ring (weights/tau/meta); proof needs kMeta >= S + 2
constexpr int kRaw = 8;         // raw-ID FIFO depth in tiles (claimer runs <= 8 tiles ahead)
constexpr int kMaxPackets = 32; // claimer chunk size (tiles per chunk)
constexpr int Heads = DOSA_INDEX_HEADS;
constexpr int kAccCols = 4 * Heads;
constexpr int kTmemCols = 2 * kAccCols;
constexpr uint32_t kGatherArrivals = kProducerThreads + kProducerWarps;  // 128 async (noinc) + 4 release
constexpr uint32_t kRawArrivals = 32 + 1;                                // 32 async (noinc) + 1 release

struct JobMeta { int row, begin, stop, failed, active_pairs, pad0, pad1, pad2; };
struct Claim { int end, row, begin, stop, failed, active_pairs, packets, pad; };
struct TileInfo { int meta, qslot, tile, last, end, row; };

template <int S> struct alignas(1024) SmemV3 {
  alignas(1024) uint8_t keys[S][128 * 128];          // 16 KB per slot, manual SW128 layout
  alignas(1024) uint8_t q[kQSlots][4 * Heads * 128];    // 32 KB per slot
  alignas(16) float meta_w[kMeta][kAccCols];
  alignas(16) float meta_tau[kMeta][4];
  JobMeta meta[kMeta];
  alignas(16) int rawid[kRaw][128];
  int rpage[kRaw];
  alignas(16) float scale[S][128];
  alignas(16) int ids[S][128];
  Claim cq[2];
  TileInfo tinfo[S];
  TileInfo binfo[2];
  alignas(8) Barrier gathered[S], k_free[S], raw_full[kRaw], raw_empty[kRaw];
  Barrier info[2], done[2], acc_free[2], jq_full[2], jq_empty[2], q_free[kQSlots];
  uint32_t tmem;
};

// ------------------------------------------------------------------------------------------ PTX helpers
enum : int { kTagJqFull = 1, kTagJqEmpty, kTagQFree, kTagKFree, kTagRawFull, kTagRawEmpty,
             kTagGathered, kTagAccFree, kTagInfo, kTagDone, kTagDrain };

__device__ __forceinline__ uint32_t smem_addr(const void *p) { return cute::cast_smem_ptr_to_uint(p); }
__device__ __forceinline__ uint32_t parity(int completion_index) { return uint32_t(completion_index) & 1u; }

__device__ __forceinline__ bool mbar_try_wait(uint32_t addr, uint32_t ph) {
  uint32_t ok;
  asm volatile("{\n\t.reg .pred P;\n\t"
               "mbarrier.try_wait.parity.shared::cta.b64 P, [%1], %2, 0x989680;\n\t"
               "selp.u32 %0, 1, 0, P;\n\t}\n"
               : "=r"(ok) : "r"(addr), "r"(ph) : "memory");
  return ok != 0u;
}
// Wait for completion #k of a barrier: callers pass parity(k). Define EXACT_V3_WATCHDOG=<spins> to turn a
// hang into a printf (block/warp/tag) + __trap() for bring-up.
__device__ __forceinline__ void mbar_wait(Barrier &b, uint32_t ph, int tag) {
  const uint32_t addr = smem_addr(&b);
#ifdef EXACT_V3_WATCHDOG
  unsigned long long spins = 0;
  while (!mbar_try_wait(addr, ph)) {
    if (++spins == (unsigned long long)(EXACT_V3_WATCHDOG)) {
      printf("exact_v10_q4h64_v3 watchdog: block=%d warp=%d lane=%d tag=%d parity=%u\n", int(blockIdx.x),
             int(threadIdx.x >> 5), int(threadIdx.x & 31), tag, ph);
      __trap();
    }
  }
#else
  (void)tag;
  while (!mbar_try_wait(addr, ph)) {
  }
#endif
}
__device__ __forceinline__ void mbar_arrive(Barrier &b) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(smem_addr(&b)) : "memory");
}
// Arrives (counting toward the expected count) once every prior cp.async of this thread has landed.
__device__ __forceinline__ void cp_async_arrive_noinc(Barrier &b) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"(smem_addr(&b)) : "memory");
}
__device__ __forceinline__ void umma_commit(Barrier &b) {
  asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];\n"
               ::"r"(smem_addr(&b)) : "memory");
}
__device__ __forceinline__ void cp_async4(void *dst, const void *src, bool fill) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" ::"r"(smem_addr(dst)), "l"(src), "r"(fill ? 4 : 0)
               : "memory");
}
__device__ __forceinline__ void cp_async16(void *dst, const void *src, bool fill) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(smem_addr(dst)), "l"(src), "r"(fill ? 16 : 0)
               : "memory");
}
__device__ __forceinline__ void cp_async_wait_all() { asm volatile("cp.async.wait_all;\n" ::: "memory"); }

// ------------------------------------------------------------------------------------------ kernel
template <bool Merged>
using KeySource = std::conditional_t<Merged, cute::TmaDescriptor, const uint8_t*>;

template <int S, bool Merged>
CUTLASS_GLOBAL void __launch_bounds__(kThreads, 1)
    exact_q4h64_v3(Args a, const __grid_constant__ KeySource<Merged> kbase) {
  static_assert(S >= 2 && S <= 6, "K ring depth");
  static_assert(kMeta >= S + 2, "meta ring must exceed the producer->consumer job lag (S + 1)");
  static_assert((kRaw & (kRaw - 1)) == 0 && (kMeta & (kMeta - 1)) == 0, "power-of-two rings");
  constexpr uint32_t Full = 0xffffffffu;
  using MathD = dosa_score_emit::Math<dosa_score_emit::Domain::OriginalH32Global20>;

  // ---- uniform early exits (before any barrier/TMEM state exists; whole CTA takes the same branch)
  const int logical = *a.live_nk;
  if (logical < a.candidate_seed || logical > a.nk) {
    for (int qr = blockIdx.x * blockDim.x + threadIdx.x; qr < a.qrows; qr += gridDim.x * blockDim.x)
      atomicOr(a.error + qr, 2);
    return;
  }
  a.nk = logical;
  a.table_width = (logical - a.candidate_seed + PacketIds - 1) / PacketIds;
  const int task_count = *a.packs, group_ids = PacketIds * a.packs[2];
  if (int(blockIdx.x) >= task_count) return;  // also covers task_count == 0

  extern __shared__ __align__(1024) uint8_t buf[];
  auto &s = *reinterpret_cast<SmemV3<S> *>(buf);
  const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
  if (t == 0) {
#pragma unroll
    for (int i = 0; i < S; ++i) {
      s.gathered[i].init(kGatherArrivals);
      s.k_free[i].init(kGroupWarps);
    }
#pragma unroll
    for (int i = 0; i < kRaw; ++i) {
      s.raw_full[i].init(kRawArrivals);
      s.raw_empty[i].init(kProducerWarps);
    }
#pragma unroll
    for (int b = 0; b < 2; ++b) {
      s.info[b].init(1);
      s.done[b].init(1);
      s.acc_free[b].init(kGroupWarps);
      s.jq_full[b].init(1);
      s.jq_empty[b].init(kProducerWarps);
    }
#pragma unroll
    for (int i = 0; i < kQSlots; ++i) s.q_free[i].init(1);
    cutlass::arch::fence_barrier_init();
    if constexpr (Merged) cute::prefetch_tma_descriptor(&kbase);
  }
  if (warp == 0) {
    cute::TMEM::Allocator1Sm().allocate(kTmemCols, &s.tmem);
    cute::TMEM::Allocator1Sm().release_allocation_lock();
    deep_gemm::ptx::tcgen05_before_thread_sync();
  }
  __syncthreads();
  deep_gemm::ptx::tcgen05_after_thread_sync();
  const uint32_t tm = deep_gemm::ptx::ld_shared(&s.tmem);

  if (warp < kConsumerWarps) {
    // =============================================================================== consumers
    const int g = warp >> 3, jh = (warp >> 2) & 1, quarter = warp & 3;
    const int cand = quarter * 32 + lane;
    const uint32_t tbuf = tm + uint32_t(g * kAccCols);
    uint32_t pend_mask = 0, pend_key = 0, pend_code[2] = {0u, 0u}, pend_off[2] = {0u, 0u};
    int pend_base = 0, pend_row = 0;
    bool has_pend = false;
    auto drain = [&]() {
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const uint32_t base = uint32_t(__shfl_sync(Full, pend_base, j));
        if ((pend_mask >> j) & 1u) {
          const int rq = pend_row * 4 + jh * 2 + j;
          const int64_t column = int64_t(base) + pend_off[j];
          if (column >= 0 && column < a.output_cap) {
            const uint32_t code = pend_code[j];
            if constexpr (Merged) {
              auto *row_ids = static_cast<uint8_t *>(a.scores) + int64_t(rq) * a.score_stride;
              reinterpret_cast<uint16_t *>(row_ids)[column] = uint16_t(pend_key);
              a.outids[int64_t(rq) * a.output_id_stride + column] = int32_t(code);
              if (code == 0x7fffffffu) atomicOr(a.error + rq, 32);
            } else {
              static_cast<uint8_t *>(a.scores)[int64_t(rq) * a.score_stride + column] = uint8_t(code);
              a.outids[int64_t(rq) * a.output_id_stride + column] = int32_t(record5::pack_word(code, pend_key));
              if (code == h32_record5::Invalid) atomicOr(a.error + rq, 32);
            }
          } else {
            atomicOr(a.error + rq, 16);
          }
        }
      }
    };
    for (int i = 0;; ++i) {
      const int p = 2 * i + g, slot = p % S;
      mbar_wait(s.info[g], parity(i), kTagInfo);           // completion #i of info[g] <-> tile p
      const TileInfo ti = s.binfo[g];
      if (ti.end) break;
      const int m = ti.meta, tile = ti.tile;
      const JobMeta jm = Merged ? JobMeta{} : s.meta[m];
      const int row = Merged ? ti.row : jm.row;
      const int active_keys = min(PacketIds, jm.stop - jm.begin - tile * PacketIds);
      const bool pair_on = (jm.active_pairs >> jh) & 1;
      float tau[2];
      // Merged jobs have four real storage rows (including padded queries).
      // Their producer already removed failed rows from the ID membership.
      // Every warp reads both queries, with a fixed final TMEM release.
      uint32_t my_mask = Merged ? 3u : 0u;
      if constexpr (Merged) {
        const float2 pair = *reinterpret_cast<const float2*>(&s.meta_tau[m][jh * 2]);
        tau[0] = pair.x;
        tau[1] = pair.y;
      } else {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          const int qg = jh * 2 + j;
          const int rq = row * 4 + qg;
          tau[j] = (rq < a.qrows) ? s.meta_tau[m][qg] : 0.0f;
          if (pair_on && rq < a.qrows && !((uint32_t(jm.failed) >> qg) & 1u)) my_mask |= (1u << j);
        }
      }
      const int my_last = Merged ? 1 : (my_mask ? (31 - __clz(my_mask)) : -1);
      // The merged output checks capacity on each reservation. The claimer
      // already excluded failed rows. Late errors remain sticky, and
      // short_topk discards the entire failed row before publication.
      int err[2] = {};
      if constexpr (!Merged) {
#pragma unroll
        for (int j = 0; j < 2; ++j)
          err[j] = ((my_mask >> j) & 1u) ? __ldcg(a.error + row * 4 + jh * 2 + j) : 0;
      }
      mbar_wait(s.done[g], parity(i), kTagDone);           // MMA(p) complete => K slot, Q and ids readable
      deep_gemm::ptx::tcgen05_after_thread_sync();
      const float lane_scale = s.scale[slot][cand];
      const uint32_t packed = uint32_t(s.ids[slot][cand]);
      // Merged uses local IDs below 65536. The uint16_t store itself
      // removes the membership bits, so keep the original word until then.
      const uint32_t key = Merged ? packed : packed + uint32_t(a.origin);
      __syncwarp();
      if (lane == 0) mbar_arrive(s.k_free[slot]);           // exactly once per warp per tile (8 / tile)
      bool released = false;
      auto release_tmem = [&]() {
        deep_gemm::ptx::tcgen05_before_thread_sync();
        __syncwarp();
        if (lane == 0) mbar_arrive(s.acc_free[g]);          // exactly once per warp per tile (8 / tile)
        released = true;
      };
      float scores[2];
      uint32_t mask = 0;
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        scores[j] = 0.0f;
        if constexpr (!Merged) {
          if (!((my_mask >> j) & 1u)) continue;
        }
        const int qg = jh * 2 + j;
        const float *wq = s.meta_w[m] + qg * Heads;
        float2 sum0 = make_float2(0, 0), sum1 = make_float2(0, 0);
        // Short jobs fold a single x16 result at a time. Keep the
        // four FP32 chains live across fragments in ascending head order.
        constexpr int width = Merged ? 16 : 32;
#pragma unroll
        for (int c = 0; c < Heads; c += width) {
          float accum[width];
#pragma unroll
          for (int off = 0; off < width; off += 16)
            dosa_score_emit::load_tmem<16>(tbuf + uint32_t(qg * Heads + c + off), accum + off);
          cutlass::arch::fence_view_async_tmem_load();
          if (c + width == Heads && j == my_last) release_tmem();
#pragma unroll
          for (int h = 0; h < width; h += 4) {
            const float2 x0 = MathD::activate(accum[h], accum[h + 1]);
            const float2 x1 = MathD::activate(accum[h + 2], accum[h + 3]);
            const float4 w = *reinterpret_cast<const float4 *>(wq + c + h);
            sum0 = __ffma2_rn(x0, make_float2(w.x, w.y), sum0);
            sum1 = __ffma2_rn(x1, make_float2(w.z, w.w), sum1);
          }
        }
        const float2 pair = __fadd2_rn(sum0, sum1);
        const float value = __fmul_rn(__fmul_rn(__fadd_rn(pair.x, pair.y), 0.5f), lane_scale);
        scores[j] = value;
        // Inactive members still drain every MMA and barrier, but never
        // enter error reporting or the Record5 reservation ballot.
        const bool active = Merged ? bool(packed & (1u << (20 + qg))) : cand < active_keys;
        if (active && !isfinite(value)) {
          atomicOr(a.error + row * 4 + qg, 8);
          err[j] |= 8;
        }
        if (active && err[j] == 0 && (!isfinite(tau[j]) || value >= tau[j])) mask |= (1u << j);
      }
      if constexpr (!Merged) {
        if (!released) release_tmem();  // empty paged pairs still give credit
      }
      if (has_pend) drain();
      uint32_t lane_bits = 0;
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const uint32_t bits = __ballot_sync(Full, (mask >> j) & 1u);
        pend_off[j] = __popc(bits & ((1u << lane) - 1u));
        lane_bits = (lane == j) ? bits : lane_bits;
        if constexpr (Merged) {
          // A warp still reserves only the set bits. Other lanes never store.
          pend_code[j] = merged_record(scores[j], tau[j]);
        } else if ((mask >> j) & 1u) {
          const float value = scores[j];
          const uint32_t cp = h32_record5::encode(value);
          const int64_t label = key;
          const bool valid = isfinite(value) && isfinite(tau[j]) && value >= tau[j] &&
                             __float_as_uint(value) != 0x80000000u && label >= 0 && label < 0x100000 &&
                             cp >= h32_record5::Min && cp <= h32_record5::Max;
          pend_code[j] = valid ? cp : h32_record5::Invalid;
        }
      }
      pend_base = 0;
      if (lane < 2 && lane_bits)
        pend_base = atomicAdd(a.outcounts + row * 4 + jh * 2 + lane, int(__popc(lane_bits)));
      pend_mask = mask;
      pend_key = key;
      pend_row = row;
      has_pend = true;
    }
    if (has_pend) drain();
    deep_gemm::ptx::tcgen05_before_thread_sync();
  } else if (warp < kMmaWarp) {
    // =============================================================================== producers
    const int pc = t - 32 * kConsumerWarps, pw = warp - kConsumerWarps;
    int p = 0;  // per-CTA tile counter, identical in all 4 producer warps
    for (int J = 0;; ++J) {
      const int js = J & 1;
      mbar_wait(s.jq_full[js], parity(J >> 1), kTagJqFull);
      const Claim cl = s.cq[js];
      __syncwarp();
      if (lane == 0) mbar_arrive(s.jq_empty[js]);           // claim copied to registers: slot free
      if (cl.end) break;
      const int row = cl.row, begin = cl.begin, stop = cl.stop, packets = cl.packets;
      const int m = J % kMeta, qs = J % kQSlots;
      if (J >= kQSlots) mbar_wait(s.q_free[qs], parity(J / kQSlots - 1), kTagQFree);  // MMAs of chunk J-3 done
      const Visibility vis = group_visibility<4>(a, row);
      const int member_filter = ~(cl.failed << 20);
      for (int u = 0; u < packets; ++u, ++p) {
        const int slot = p % S, rs = p % kRaw;
        if (p >= S) mbar_wait(s.k_free[slot], parity(p / S - 1), kTagKFree);  // tile p-S consumed
        if (u == 0) {
          // meta slot m was last used by chunk J-kMeta <= J-(S+2); every live reader is on tile >= p-S-1.
          if (!Merged && pc == 0) {
            JobMeta jm;
            jm.row = row; jm.begin = begin; jm.stop = stop; jm.failed = cl.failed;
            jm.active_pairs = cl.active_pairs; jm.pad0 = 0; jm.pad1 = 0; jm.pad2 = 0;
            s.meta[m] = jm;
          }
          if (pc < 4) s.meta_tau[m][pc] = (Merged || row * 4 + pc < a.qrows) ? a.tau[row * 4 + pc] : 0.0f;
          for (int i = pc; i < kAccCols; i += kProducerThreads)
            s.meta_w[m][i] = (Merged || row * 4 + (i / Heads) < a.qrows) ? a.w[row * kAccCols + i] : 0.0f;
          for (int i = pc; i < 4 * Heads * 8; i += kProducerThreads) {
            const bool inside = Merged || row * 4 + i / (Heads * 8) < a.qrows;
            const uint4 *src = inside ? reinterpret_cast<const uint4 *>(a.q + uint64_t(row) * 4 * Heads * 128) + i
                                      : reinterpret_cast<const uint4 *>(a.q);
            cp_async16(reinterpret_cast<uint4 *>(s.q[qs]) + swizzle(i / 8, i % 8), src, inside);
          }
        }
        mbar_wait(s.raw_full[rs], parity(p / kRaw), kTagRawFull);
        const int page = s.rpage[rs];
        const bool active = begin + u * PacketIds + pc < stop;
        const bool address = active && page >= 0 && page < a.pool_pages;
        const int raw = address ? s.rawid[rs][pc] : 0;
        const int id = Merged ? (raw & 0xfffff) : raw;
        __syncwarp();
        if (lane == 0) mbar_arrive(s.raw_empty[rs]);
        bool valid = address && id >= 0 && id < a.nk;
        if (valid && (!Merged || (raw >> 20) == 15)) {
          const int64_t visible_id = int64_t(id) + a.origin;
          valid = visible_id >= vis.begin && visible_id < vis.end;
        }
        const int v = valid ? id : 0;
        s.ids[slot][pc] = Merged ? (valid ? (raw & member_filter) : 0) : v;
        cp_async4(&s.scale[slot][pc], a.scale + v, valid);
        if constexpr (!Merged) {
          const int c = lane & 7;
#pragma unroll
          for (int k = 0; k < 8; ++k) {
            const int rr = k * 4 + (lane >> 3), r = pw * 32 + rr;
            const int src_id = __shfl_sync(Full, v, rr);
            cp_async16(s.keys[slot] + r * 128 + ((c ^ (r & 7)) << 4), kbase + int64_t(src_id) * 128 + c * 16, true);
          }
        }
        const bool bad = page < 0 || page >= a.pool_pages || (active && !valid);
        if (__any_sync(Full, bad) && lane == 0) flag_group<4>(a, row, 1);
        if (pc == 0) {
          TileInfo ti;
          ti.meta = m; ti.qslot = qs; ti.tile = u; ti.last = (u == packets - 1) ? 1 : 0; ti.end = 0; ti.row = Merged ? row : 0;
          s.tinfo[slot] = ti;
        }
        if constexpr (Merged) {
          // Eight lanes per producer warp gather 4 rows apiece. The
          // original four metadata arrivals now also declare TMA bytes.
          // All 128 cp.async arrivals for scale and Q remain independent.
          const int src = 4 * (lane & 7);
          const int4 coords = make_int4(__shfl_sync(Full, v, src), __shfl_sync(Full, v, src+1),
                                        __shfl_sync(Full, v, src+2), __shfl_sync(Full, v, src+3));
          __syncwarp();
          if (lane == 0) s.gathered[slot].arrive_and_expect_tx(32 * 128);
          __syncwarp();
          if (lane < 8) {
            const int r = 32 * pw + src;
            // One request per issuing lane, as in the scattered scan.
            asm volatile(
                "cp.async.bulk.tensor.2d.shared::cluster.global.tile::gather4.mbarrier::complete_tx::bytes "
                "[%0], [%1, {%3,%4,%5,%6,%7}], [%2];"
                :: "r"(smem_addr(s.keys[slot] + r * 128)), "l"(reinterpret_cast<uint64_t>(&kbase)),
                   "r"(smem_addr(&s.gathered[slot])), "r"(0), "r"(coords.x), "r"(coords.y),
                   "r"(coords.z), "r"(coords.w) : "memory");
          }
          cp_async_arrive_noinc(s.gathered[slot]);
        } else {
          cp_async_arrive_noinc(s.gathered[slot]);
          __syncwarp();
          if (lane == 0) mbar_arrive(s.gathered[slot]);
        }
      }
    }
    {  // end sentinel: one more tile through the same FIFO, same arrival counts
      const int slot = p % S;
      if (p >= S) mbar_wait(s.k_free[slot], parity(p / S - 1), kTagKFree);
      if (pc == 0) {
        TileInfo ti;
        ti.meta = 0; ti.qslot = 0; ti.tile = 0; ti.last = 0; ti.end = 1; ti.row = 0;
        s.tinfo[slot] = ti;
      }
      cp_async_arrive_noinc(s.gathered[slot]);
      __syncwarp();
      if (lane == 0) mbar_arrive(s.gathered[slot]);
    }
    cp_async_wait_all();
  } else if (warp == kMmaWarp) {
    // =============================================================================== MMA issuer
    if (lane == 0) {
      int chunks = 0;  // q_free commits issued (one per chunk, slot = chunk % kQSlots)
      for (int p = 0;; ++p) {
        const int slot = p % S, b = p & 1;
        mbar_wait(s.gathered[slot], parity(p / S), kTagGathered);
        cutlass::arch::fence_view_async_shared();          // cp.async (generic) writes -> tcgen05 (async proxy)
        const TileInfo ti = s.tinfo[slot];
        if (p >= 2) mbar_wait(s.acc_free[b], parity((p >> 1) - 1), kTagAccFree);  // tile p-2 drained
        s.binfo[b] = ti;
        mbar_arrive(s.info[b]);
        if (ti.end) {
          const int p2 = p + 1, b2 = p2 & 1;
          if (p2 >= 2) mbar_wait(s.acc_free[b2], parity((p2 >> 1) - 1), kTagAccFree);  // tile p-1 drained
          s.binfo[b2] = ti;
          mbar_arrive(s.info[b2]);
          // Drain: never leave a tcgen05.commit arrival in flight at CTA exit (v2 defect).
          for (int j = max(0, chunks - kQSlots); j < chunks; ++j)
            mbar_wait(s.q_free[j % kQSlots], parity(j / kQSlots), kTagDrain);
          break;
        }
        deep_gemm::ptx::tcgen05_after_thread_sync();
        dosa_score_emit::issue_h32_mma<128, kAccCols>(
            reinterpret_cast<cutlass::float_e4m3_t *>(s.keys[slot]),
            reinterpret_cast<cutlass::float_e4m3_t *>(s.q[ti.qslot]), 0, tm + uint32_t(b * kAccCols),
            smem_addr(&s.done[b]));
        if (ti.last) {
          umma_commit(s.q_free[ti.qslot]);
          ++chunks;
        }
      }
    }
    __syncwarp();
  } else {
    // =============================================================================== claimer
    // lane-0 remainder of the current job (jobs > kMaxPackets packets are emitted as several chunks)
    int r_row = 0, r_begin = 0, r_stop = 0, r_failed = 0, r_active = 0;
    bool r_have = false;
    int r = 0;  // raw-ring tile counter (== producer tile counter p for the same tile)
    for (int J = 0;; ++J) {
      const int js = J & 1;
      if (J >= 2) mbar_wait(s.jq_empty[js], parity((J >> 1) - 1), kTagJqEmpty);
      if (lane == 0) {
        Claim c{};
        for (;;) {
          if (r_have) {
            c.end = 0; c.row = r_row; c.begin = r_begin;
            c.stop = min(r_stop, r_begin + kMaxPackets * PacketIds);
            c.failed = r_failed; c.active_pairs = r_active;
            r_begin = c.stop;
            r_have = r_begin < r_stop;
            break;
          }
          const int job = atomicAdd(a.cursor, 1);
          if (job >= task_count) { c.end = 1; break; }
          const int2 task = a.tasks[job];
          const int row = task.x, begin = task.y;
          int stop = min(begin + group_ids, a.counts[row]);
          int failed = 0, active_pairs = 0;
          if (row * 4 >= a.qrows || begin >= stop) {
            stop = begin;
          } else {
            for (int pp = 0; pp < 2; ++pp) {
              const int base_q = row * 4 + pp * 2;
              const int real_p = min(2, max(0, a.qrows - base_q));
              if (real_p == 0) continue;
              int fp = 0;
              for (int j = 0; j < real_p; ++j)
                if (a.error[base_q + j] != 0) fp |= (1 << j);
              bool common = true;
              if constexpr (Merged)
                if (fp) common = mark_failed_solos(a, row, fp << (pp * 2));
              if (fp == (1 << real_p) - 1) {
                if (common) flag_group<2>(a, row * 2 + pp, 4);
                failed |= (fp << (pp * 2));
              } else {
                active_pairs |= (1 << pp);
                failed |= (fp << (pp * 2));
              }
            }
            if (active_pairs == 0) stop = begin;
          }
          if (begin < stop) {
            r_row = row; r_begin = begin; r_stop = stop; r_failed = failed; r_active = active_pairs; r_have = true;
          }
        }
        c.packets = c.end ? 0 : (c.stop - c.begin + PacketIds - 1) / PacketIds;
        s.cq[js] = c;
      }
      __syncwarp();
      const Claim cl = s.cq[js];
      __syncwarp();
      if (lane == 0) mbar_arrive(s.jq_full[js]);
      if (cl.end) break;
      int pg = -1;
      if constexpr (Merged) {
        pg = cl.row * a.table_width + cl.begin / PacketIds;
      } else if (lane < cl.packets) {
        const int packet = cl.begin / PacketIds + lane;
        pg = (cl.begin >= 0 && packet < a.table_width) ? a.page_table[int64_t(cl.row) * a.table_stride + packet] : -1;
      }
      for (int u = 0; u < cl.packets; ++u, ++r) {
        const int rs = r % kRaw;
        if (r >= kRaw) mbar_wait(s.raw_empty[rs], parity(r / kRaw - 1), kTagRawEmpty);
        const int page = Merged ? pg + u : __shfl_sync(Full, pg, u);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const int cand = k * 32 + lane;
          const bool active = cl.begin + u * PacketIds + cand < cl.stop;
          const bool address = active && page >= 0 && page < a.pool_pages;
          cp_async4(&s.rawid[rs][cand], a.ids + (address ? int64_t(page) * a.pool_stride + cand : 0), address);
        }
        if (lane == 0) s.rpage[rs] = page;
        cp_async_arrive_noinc(s.raw_full[rs]);              // 32: raw IDs landed
        __syncwarp();
        if (lane == 0) mbar_arrive(s.raw_full[rs]);         // 1: releases rpage store
      }
    }
    cp_async_wait_all();
  }
  __syncthreads();
  if (warp == 0) {
    deep_gemm::ptx::tcgen05_after_thread_sync();
    cute::TMEM::Allocator1Sm().free(tm, kTmemCols);
  }
}

// ------------------------------------------------------------------------------------------ host
template <int S, bool Merged> inline void configure_device(int dev) {
  static std::once_flag flags[64];
  TORCH_CHECK(dev >= 0 && dev < 64, "exact_v10_q4h64_v3: device index out of range");
  std::call_once(flags[dev], [] {
    constexpr int bytes = int(sizeof(SmemV3<S>));
    C10_CUDA_CHECK(cudaFuncSetAttribute(exact_q4h64_v3<S, Merged>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
    C10_CUDA_CHECK(cudaFuncSetAttribute(exact_q4h64_v3<S, Merged>, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
  });
}

template <int S = 4, bool CpK = true, bool Merged = false>
void run(torch::Tensor q, torch::Tensor k, torch::Tensor scale, torch::Tensor weights, torch::Tensor tau,
         torch::Tensor ids, torch::Tensor counts, torch::Tensor tasks, torch::Tensor packs, torch::Tensor scores,
         torch::Tensor outids, torch::Tensor outcounts, int64_t origin, int64_t sms, torch::Tensor page_table,
         int64_t pool_pages, torch::Tensor starts, torch::Tensor ends, torch::Tensor error, torch::Tensor live_nk,
         int64_t seed) {
  static_assert(CpK, "v3 uses cooperative cp.async K rows only");
  static_assert(sizeof(SmemV3<S>) <= 232448, "SmemV3 exceeds 227 KB");
  TORCH_CHECK(q.is_cuda() && q.dim() == 3 && q.size(1) == Heads && q.size(2) == 128 && q.element_size() == 1 &&
              q.is_contiguous());
  c10::cuda::CUDAGuard guard(q.device());
  int64_t qr = q.size(0), streams = (qr + 3) / 4;
  auto stream = at::cuda::getCurrentCUDAStream();
  auto group_tasks = Merged ? tasks : torch::empty_like(tasks);
  auto state = Merged ? packs : torch::zeros({3}, counts.options());
  if constexpr (Merged) {
    TORCH_CHECK(scores.stride(0) % 2 == 0 && packs.numel() == 3 && origin == 0 && qr % 4 == 0 && k.size(0) <= 65536,
                "merged Q4 requires three scheduler words, full groups and local IDs");
  } else {
    filter_groups<4><<<4 * sms, 128, 0, stream>>>(
        reinterpret_cast<const int2 *>(tasks.data_ptr<int>()), packs.data_ptr<int>(),
        reinterpret_cast<int2 *>(group_tasks.data_ptr<int>()), state.data_ptr<int>(), 8 * sms, tasks.size(0),
        counts.data_ptr<int>(), page_table.size(1), streams, qr, error.data_ptr<int>(), live_nk.data_ptr<int>(),
        int(k.size(0)), int(seed));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  Args a{static_cast<const uint8_t *>(q.data_ptr()), weights.data_ptr<float>(), scale.data_ptr<float>(),
         tau.data_ptr<float>(), ids.data_ptr<int>(), counts.data_ptr<int>(), state.data_ptr<int>(),
         reinterpret_cast<const int2 *>(group_tasks.data_ptr<int>()), scores.data_ptr(), outids.data_ptr<int>(),
         outcounts.data_ptr<int>(), int(k.size(0)), int(scores.size(1)), int(origin), ids.stride(0),
         state.data_ptr<int>() + 1, page_table.data_ptr<int>(), starts.data_ptr<int>(), ends.data_ptr<int>(),
         error.data_ptr<int>(), int(qr), int(streams), int(page_table.size(1)), int(pool_pages),
         int(std::min(scores.size(1) / (Merged ? 2 : 1), outids.size(1))), page_table.stride(0), ids.stride(0), scores.stride(0),
         outids.stride(0), live_nk.data_ptr<int>(), int(seed)};
  configure_device<S, Merged>(q.device().index());
  constexpr int bytes = int(sizeof(SmemV3<S>));
  if constexpr (Merged) {
    const auto map = make_map(k.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_UINT8, {128, cuuint64_t(k.size(0))},
                              {128}, {128, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
    exact_q4h64_v3<S, Merged><<<int(sms), kThreads, bytes, stream>>>(a, map);
  } else {
    exact_q4h64_v3<S, Merged><<<int(sms), kThreads, bytes, stream>>>(a, static_cast<const uint8_t *>(k.data_ptr()));
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
} // namespace exact_v10_q4h64_v3
