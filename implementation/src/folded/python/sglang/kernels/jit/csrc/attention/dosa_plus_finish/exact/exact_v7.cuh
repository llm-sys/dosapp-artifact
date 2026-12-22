#pragma once
// v7 exact rescoring for the common (BQ2 pair / BQ4) Record5 completion.
// v4 (S=2) with per-query reduction (TMEM released after the last active query's load),
// cooperative cp.async K rows (4 rows per warp instruction) or TMA gather4, optional
// mbarrier suspend-time hint on waits, float4 weight loads.
//
// Same candidates, validity/visibility predicates, FP8 UMMA descriptor and K
// order, FP32 reduction order, Record5 encoding and error bits as
// live_record5_completion::exact<BQ,false,true,1>. Schedule differences:
//   * no CTA-wide barrier inside the tile loop; TMEM reuse is handed to the MMA
//     issuer through an mbarrier, so MMA(t+1) overlaps tile t's epilogue;
//   * work-item page entries staged in smem once; raw IDs fetched with cp.async
//     (4-deep ring), K scales S tiles ahead;
//   * each warp publishes its own 32 candidates; K rows are fetched S tiles
//     ahead either by TMA gather4 (lane 0) or by per-thread 16-byte cp.async;
//   * each warp reserves its own records; stores are written one tile later.
#include "../live_nk/paged_score_access_live.cuh"

namespace exact_v7 {
using namespace live_record5_completion;
using Barrier = cutlass::arch::ClusterTransactionBarrier;

template <int BQ, int H, int S = 2> struct alignas(1024) Smem {
  alignas(1024) uint8_t keys[S][128 * 128];
  alignas(1024) uint8_t q[BQ * H * 128];
  alignas(128) float weights[BQ * H];
  alignas(128) float scale[4][128];
  alignas(128) int ids[S][128];
  alignas(128) int rawid[4][128];
  int pages[32];
  Barrier gathered[S], done, tmem_free;
  uint32_t tmem, tmem_count;
  int job[5];
};

__device__ __forceinline__ void cp_async4(void *dst, const void *src, bool fill) {
  const uint32_t d = cute::cast_smem_ptr_to_uint(dst);
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" ::"r"(d), "l"(src), "r"(fill ? 4 : 0)
               : "memory");
}
__device__ __forceinline__ void cp_async16(void *dst, const void *src, bool fill) {
  const uint32_t d = cute::cast_smem_ptr_to_uint(dst);
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(d), "l"(src), "r"(fill ? 16 : 0)
               : "memory");
}
template <int Hint> __device__ __forceinline__ void mbar_wait(Barrier &b, uint32_t phase) {
  if constexpr (Hint == 0) {
    b.wait(phase);
  } else {
    const uint32_t addr = cute::cast_smem_ptr_to_uint(&b);
    asm volatile(
        "{\n.reg .pred p;\nWAIT_%=:\n"
        "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1, %2;\n"
        "@!p bra WAIT_%=;\n}\n" ::"r"(addr), "r"(phase), "n"(Hint) : "memory");
  }
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
}
__device__ __forceinline__ void prefetch_l2_row(const void *p) {
  asm volatile("cp.async.bulk.prefetch.L2.global [%0], 128;\n" ::"l"(p) : "memory");
}

template <int BQ, int H, bool CpK, int Hint, bool ErrAhead, int MinBlocks = 4, bool Merged = false>
CUTLASS_GLOBAL void __launch_bounds__(128, MinBlocks)
    exact(Args a, const uint8_t *__restrict__ kbase, const __grid_constant__ cute::TmaDescriptor map) {
  static_assert((((BQ == 2 || BQ == 4) && BQ * H == 128) || (BQ == 1 && (H == 32 || H == 64))) && H % 16 == 0);
  static_assert(!Merged || (BQ == 4 && CpK));
  constexpr int S = 2;
  constexpr int Parts = BQ == 2 ? 2 : 1, CQ = BQ == 2 ? 4 : BQ;
  constexpr uint32_t Full = 0xffffffffu;
  using MathD = dosa_score_emit::Math<dosa_score_emit::Domain::OriginalH32Global20>;
  const int logical = *a.live_nk;
  if (logical < a.candidate_seed || logical > a.nk) {
    for (int qr = blockIdx.x * blockDim.x + threadIdx.x; qr < a.qrows; qr += gridDim.x * blockDim.x)
      atomicOr(a.error + qr, 2);
    return;
  }
  a.nk = logical;
  a.table_width = (logical - a.candidate_seed + PacketIds - 1) / PacketIds;
  const int task_count = *a.packs * Parts, group_ids = PacketIds * a.packs[2];
  if (blockIdx.x >= task_count) return;
  extern __shared__ __align__(1024) uint8_t buf[];
  auto &s = *reinterpret_cast<Smem<BQ, H, S> *>(buf);
  const int t = threadIdx.x, warp = t / 32, lane = t % 32;
  if (t == 0) {
#pragma unroll
    for (int i = 0; i < S; ++i) s.gathered[i].init(4);
    s.done.init(1);
    s.tmem_free.init(4);
    s.tmem_count = 0;
    cutlass::arch::fence_barrier_init();
    cute::prefetch_tma_descriptor(&map);
  }
  if (warp == 0) {
    cute::TMEM::Allocator1Sm().allocate(BQ * H, &s.tmem);
    cute::TMEM::Allocator1Sm().release_allocation_lock();
  }
  __syncthreads();
  const uint32_t tm = deep_gemm::ptx::ld_shared(&s.tmem);
  // Every thread tracks every barrier phase, so any warp may issue the MMA.
  uint32_t gather_phases = 0, done_phase = 0, free_phase = 0;
  for (;;) {
    if (t == 0) {
      const int job = atomicAdd(a.cursor, 1);
      int row = 0, begin = 0, stop = 0, failed = 0;
      if (job < task_count) {
        const int2 task = a.tasks[job / Parts];
        row = task.x * Parts + job % Parts;
        begin = task.y;
        stop = min(begin + group_ids, a.counts[task.x]);
        if (row * BQ >= a.qrows || begin >= stop) {
          stop = begin;
        } else {
          for (int qb = 0; qb < BQ; ++qb)
            if (row * BQ + qb < a.qrows && a.error[row * BQ + qb] != 0) failed |= 1 << qb;
          const int real = min(BQ, a.qrows - row * BQ);
          bool common = true;
          if constexpr (Merged)
            if (failed) common = mark_failed_solos(a, row, failed);
          if (failed == (1 << real) - 1) {
            if (common) flag_group<BQ>(a, row, 4);
            stop = begin;
          }
        }
      }
      s.job[0] = job; s.job[1] = row; s.job[2] = begin; s.job[3] = stop; s.job[4] = failed;
    }
    __syncthreads();
    const int job = s.job[0];
    if (job >= task_count) break;
    const int row = s.job[1], begin = s.job[2], stop = s.job[3];
    const uint32_t failed = uint32_t(s.job[4]);
    if (begin >= stop) {
      __syncthreads();
      continue;
    }
    const int pool_row = BQ == 2 ? row / 2 : row;
    const int packets = (stop - begin + PacketIds - 1) / PacketIds;
    for (int i = t; i < BQ * H * 8; i += 128) {
      const bool inside = row * BQ + i / (H * 8) < a.qrows;
      const uint4 *src = inside ? reinterpret_cast<const uint4 *>(a.q + uint64_t(row) * BQ * H * 128) + i
                                : reinterpret_cast<const uint4 *>(a.q);
      cp_async16(reinterpret_cast<uint4 *>(s.q) + swizzle(i / 8, i % 8), src, inside);
    }
    cp_async_commit();
    for (int h = t; h < BQ * H; h += 128)
      s.weights[h] = row * BQ + h / H < a.qrows ? a.w[row * BQ * H + h] : 0.0f;
    if (!Merged && t < packets) {
      const int packet = begin / PacketIds + t;
      s.pages[t] = (begin >= 0 && packet < a.table_width)
                       ? a.page_table[int64_t(pool_row) * a.table_stride + packet] : -1;
    }
    const Visibility vis = group_visibility<CQ>(a, pool_row);
    float tau[BQ];
    uint32_t active_mask = 0;
#pragma unroll
    for (int qb = 0; qb < BQ; ++qb) {
      tau[qb] = row * BQ + qb < a.qrows ? a.tau[row * BQ + qb] : 0.0f;
      if (row * BQ + qb < a.qrows && !((failed >> qb) & 1u)) active_mask |= 1u << qb;
    }
    const int last_active = 31 - __clz(active_mask);
    cp_async_wait<0>();
    cutlass::arch::fence_view_async_shared();
    __syncthreads();

    auto address_of = [&](int tile, int &page) -> bool {
      page = Merged ? pool_row * a.table_width + begin / PacketIds + tile : s.pages[tile];
      const bool active = begin + tile * PacketIds + t < stop;
      return active && page >= 0 && page < a.pool_pages;
    };
    // Own candidate ID of `tile` -> rawid ring (4 deep).
    auto load_raw = [&](int tile) {
      int page;
      const bool address = address_of(tile, page);
      cp_async4(&s.rawid[tile & 3][t], a.ids + (address ? int64_t(page) * a.pool_stride + t : 0), address);
    };
    // Original load_future predicate; the scale is fetched only for valid IDs.
    auto publish = [&](int tile) -> bool {
      const int slot = tile % S;
      int page;
      const bool address = address_of(tile, page);
      const bool active = begin + tile * PacketIds + t < stop;
      const int raw = address ? s.rawid[tile & 3][t] : 0;
      const int id = Merged ? (raw & 0xfffff) : raw;
      bool valid = address && id >= 0 && id < a.nk;
      // The compactor checks partial members against their individual intervals.
      if (valid && (!Merged || (raw >> 20) == 15)) {
        const int64_t visible_id = int64_t(id) + a.origin;
        valid = visible_id >= vis.begin && visible_id < vis.end;
      }
      const int v = valid ? id : 0;
      s.ids[slot][t] = Merged ? (valid ? raw : 0) : v;
      cp_async4(&s.scale[tile & 3][t], a.scale + v, valid);
      if constexpr (CpK) {
        // Warp copies its 32 rows, 4 rows per instruction (lane -> row lane/8, 16-byte chunk lane%8),
        // into the 128B-swizzled UMMA layout (chunk c of row r at c ^ (r % 8)). Row IDs come from
        // the owning lane by shuffle; invalid candidates copy row 0, like the TMA coordinate 0.
        const int c = lane & 7;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int rr = i * 4 + (lane >> 3), r = warp * 32 + rr;
          const int src_id = __shfl_sync(Full, v, rr);
          cp_async16(s.keys[slot] + r * 128 + ((c ^ (r & 7)) << 4), kbase + int64_t(src_id) * 128 + c * 16, true);
        }
      }
      return page < 0 || page >= a.pool_pages || (active && !valid);
    };
    auto flag_bad = [&](bool bad) {
      if (__any_sync(Full, bad) && lane == 0) flag_group<CQ>(a, pool_row, 1);
    };
    // Each warp gathers the 32 rows whose IDs it published itself.
    auto gather_warp = [&](int tile) {
      if constexpr (CpK) return;
      const int slot = tile % S;
      __syncwarp();
      if (lane == 0) {
        s.gathered[slot].arrive_and_expect_tx(32 * 128);
#pragma unroll
        for (int p = 0; p < 8; ++p) {
          const int r = warp * 32 + p * 4;
          const int4 coord = *reinterpret_cast<const int4 *>(s.ids[slot] + r);
          deep_gemm::ptx::tma_gather4(&map, s.gathered[slot], s.keys[slot] + r * 128, 0, coord,
                                      static_cast<uint64_t>(cute::TMA::CacheHintSm90::EVICT_NORMAL));
        }
      }
    };
    // Only the issuing thread waits; all threads advance gather_phases.
    // CpK: this warp's row copies of `tile` are complete; publish them to the async proxy.
    auto release_rows = [&](int tile) {
      if constexpr (CpK) {
        cutlass::arch::fence_view_async_shared();
        __syncwarp();
        if (lane == 0) s.gathered[tile % S].arrive();
      }
    };
    auto issue_mma = [&](int tile) {
      const int slot = tile % S;
      mbar_wait<Hint>(s.gathered[slot], (gather_phases >> slot) & 1u);
      deep_gemm::ptx::tcgen05_after_thread_sync();
      dosa_score_emit::issue_h32_mma<128, BQ * H>(
          reinterpret_cast<cutlass::float_e4m3_t *>(s.keys[slot]),
          reinterpret_cast<cutlass::float_e4m3_t *>(s.q), 0, tm, cute::cast_smem_ptr_to_uint(&s.done));
    };
    // cp.async groups per thread (P(u) = scale [+ K rows] of tile u, R(u) = raw ID of tile u):
    // prologue  P(0) R(S) P(1..S-1) R(S+1); tile t commits P(t+S) after done(t), R(t+S+2) at its end.
    // At tile t (t>0) wait_group 2 completes R(t+S) and P(t); CpK with S=2 also needs P(t+1): 1.
#pragma unroll
    for (int u = 0; u < S; ++u)
      if (u < packets) load_raw(u);
    cp_async_commit();
    cp_async_wait<0>();
    bool bad = publish(0);
    cp_async_commit();
    if (S < packets) load_raw(S);
    cp_async_commit();
#pragma unroll
    for (int u = 1; u < S; ++u)
      if (u < packets) bad |= publish(u);
    cp_async_commit();
    flag_bad(bad);
    if (S + 1 < packets) load_raw(S + 1);
    cp_async_commit();
#pragma unroll
    for (int u = 0; u < S; ++u)
      if (u < packets) gather_warp(u);
    if constexpr (CpK) {
      cp_async_wait<3>();
      release_rows(0);
    }
    if (t == 0) issue_mma(0);
    gather_phases ^= 1u;

    uint32_t pend_mask = 0, pend_key = 0, pend_code[BQ], pend_off[BQ];
    int pend_base = 0;
    auto drain = [&]() {
#pragma unroll
      for (int qb = 0; qb < BQ; ++qb) {
        const uint32_t base = uint32_t(__shfl_sync(Full, pend_base, qb));
        if ((pend_mask >> qb) & 1u) {
          const int rq = row * BQ + qb;
          const int64_t column = int64_t(base) + pend_off[qb];
          if (column >= 0 && column < a.output_cap) {
            const uint32_t code = pend_code[qb];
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

    int err_next[BQ];
#pragma unroll
    for (int qb = 0; qb < BQ; ++qb)
      err_next[qb] = (ErrAhead && ((active_mask >> qb) & 1u)) ? __ldcg(a.error + row * BQ + qb) : 0;
    for (int tile = 0; tile < packets; ++tile) {
      const int slot = tile % S;
      const int active_keys = min(PacketIds, stop - begin - tile * PacketIds);
      int err[BQ];
#pragma unroll
      for (int qb = 0; qb < BQ; ++qb)
        err[qb] = ErrAhead ? err_next[qb] : (((active_mask >> qb) & 1u) ? __ldcg(a.error + row * BQ + qb) : 0);
      mbar_wait<Hint>(s.done, done_phase);
      done_phase ^= 1u;
      deep_gemm::ptx::tcgen05_after_thread_sync();
      if (tile == 0 || (CpK && S == 2)) cp_async_wait<1>(); else cp_async_wait<2>();
      if (tile + 1 < packets) release_rows(tile + 1);
      const float lane_scale = s.scale[tile & 3][t];
      const uint32_t packed = uint32_t(s.ids[slot][t]);
      const uint32_t key = uint32_t(int64_t(Merged ? (packed & 0xfffffu) : packed) + a.origin);
      if (tile + S < packets) {
        // MMA(t) has drained keys[slot]; this thread's scale/ID are in registers.
        flag_bad(publish(tile + S));
        gather_warp(tile + S);
      }
      cp_async_commit();
      float scores[BQ];
      uint32_t mask = 0;
      auto release_tmem = [&]() {
        deep_gemm::ptx::tcgen05_before_thread_sync();
        __syncwarp();
        if (lane == 0) s.tmem_free.arrive();
        if (t == 0) {
          mbar_wait<Hint>(s.tmem_free, free_phase);
          issue_mma(tile + 1);
        }
        free_phase ^= 1u;
        gather_phases ^= 1u << ((tile + 1) % S);
      };
      if (active_mask == 0 && tile + 1 < packets) release_tmem();
#pragma unroll
      for (int qb = 0; qb < BQ; ++qb) {
        scores[qb] = 0.0f;
        if (!((active_mask >> qb) & 1u)) continue;
        float accum[H];
#pragma unroll
        for (int part = 0; part < H / 16; ++part)
          dosa_score_emit::load_tmem<16>(tm + qb * H + part * 16, accum + part * 16);
        cutlass::arch::fence_view_async_tmem_load();
        if (qb == last_active && tile + 1 < packets) release_tmem();
        float2 sum0 = make_float2(0, 0), sum1 = make_float2(0, 0);
#pragma unroll
        for (int h = 0; h < H; h += 4) {
          const float2 x0 = MathD::activate(accum[h], accum[h + 1]);
          const float2 x1 = MathD::activate(accum[h + 2], accum[h + 3]);
          const float4 w = *reinterpret_cast<const float4 *>(&s.weights[qb * H + h]);
          sum0 = __ffma2_rn(x0, make_float2(w.x, w.y), sum0);
          sum1 = __ffma2_rn(x1, make_float2(w.z, w.w), sum1);
        }
        const float2 pair = __fadd2_rn(sum0, sum1);
        const float value = __fmul_rn(__fmul_rn(__fadd_rn(pair.x, pair.y), 0.5f), lane_scale);
        scores[qb] = value;
        // Keep all TMEM loads and releases warp-uniform. Only eligible
        // query/key pairs can produce records or numerical errors.
        const bool active = t < active_keys && (!Merged || (packed & (1u << (20 + qb))));
        if (active && !isfinite(value)) {
          atomicOr(a.error + row * BQ + qb, 8);
          err[qb] |= 8;
        }
        if (active && err[qb] == 0 && (!isfinite(tau[qb]) || value >= tau[qb])) mask |= 1u << qb;
      }
      if (tile > 0) drain();
      uint32_t lane_bits = 0;
#pragma unroll
      for (int qb = 0; qb < BQ; ++qb) {
        const uint32_t bits = __ballot_sync(Full, (mask >> qb) & 1u);
        pend_off[qb] = __popc(bits & ((1u << lane) - 1u));
        lane_bits = lane == qb ? bits : lane_bits;
        uint32_t code = 0;
        if ((mask >> qb) & 1u) {
          const float value = scores[qb];
          const uint32_t cp = h32_record5::encode(value);
          const int64_t label = key;
          const bool valid = isfinite(value) && isfinite(tau[qb]) && value >= tau[qb] &&
                             __float_as_uint(value) != 0x80000000u && label >= 0 && label < 0x100000 &&
                             cp >= h32_record5::Min && cp <= h32_record5::Max;
          if constexpr (Merged) code = valid ? __float_as_uint(value) : 0x7fffffffu;
          else code = valid ? cp : h32_record5::Invalid;
        }
        pend_code[qb] = code;
      }
      // One atomic instruction per warp (lane q reserves query q); its result is
      // consumed by the next tile's drain, so the round trip overlaps a tile.
      pend_base = 0;
      if (lane < BQ && lane_bits) pend_base = atomicAdd(a.outcounts + row * BQ + lane, int(__popc(lane_bits)));
      pend_mask = mask;
      pend_key = key;
      if (tile + S + 2 < packets) load_raw(tile + S + 2);
      cp_async_commit();
      if constexpr (ErrAhead)
        if (tile + 1 < packets) {
#pragma unroll
          for (int qb = 0; qb < BQ; ++qb)
            err_next[qb] = ((active_mask >> qb) & 1u) ? __ldcg(a.error + row * BQ + qb) : 0;
        }
    }
    drain();
    cp_async_wait<0>();
    deep_gemm::ptx::tcgen05_before_thread_sync();
  }
  if (warp == 0) cute::TMEM::Allocator1Sm().free(tm, BQ * H);
}
} // namespace exact_v7

namespace exact_v7_host {
template <int BQ, int H, bool CpK, int Hint, bool ErrAhead, int MinBlocks = 4, bool Merged = false>
void run(torch::Tensor q, torch::Tensor k, torch::Tensor scale, torch::Tensor weights, torch::Tensor tau,
         torch::Tensor ids, torch::Tensor counts, torch::Tensor tasks, torch::Tensor packs, torch::Tensor scores,
         torch::Tensor outids, torch::Tensor outcounts, int64_t origin, int64_t sms, torch::Tensor page_table,
         int64_t pool_pages, torch::Tensor starts, torch::Tensor ends, torch::Tensor error, torch::Tensor live_nk,
         int64_t seed) {
  using namespace live_record5_completion;
  TORCH_CHECK(q.is_cuda() && q.dim() == 3 && q.size(1) == H && q.size(2) == 128 && q.element_size() == 1 &&
                  q.is_contiguous(), "q CUDA contiguous [Q,H,128] bytes");
  c10::cuda::CUDAGuard guard(q.device());
  for (const auto &x : {k, scale, weights, tau, ids, counts, tasks, packs, scores, outids, outcounts, page_table,
                        starts, ends, error})
    TORCH_CHECK(x.is_cuda() && x.device() == q.device(), "paged exact tensors share a CUDA device");
  constexpr int CandidateQueries = BQ == 2 ? 4 : BQ;
  int64_t qr = q.size(0), streams = (qr + CandidateQueries - 1) / CandidateQueries;
  TORCH_CHECK(qr > 0 && qr <= std::numeric_limits<int>::max() && sms > 0 && sms < 65536, "positive supported Q/SM count");
  TORCH_CHECK(k.dim() == 2 && k.size(1) == 128 && k.element_size() == 1 && k.is_contiguous() && k.size(0) > 0 &&
                  k.size(0) <= (1 << 20), "K contiguous byte [K,128]");
  TORCH_CHECK(scale.scalar_type() == torch::kFloat && scale.is_contiguous() && scale.numel() >= k.size(0), "contiguous F32 K scales");
  TORCH_CHECK(weights.scalar_type() == torch::kFloat && weights.sizes() == torch::IntArrayRef({qr, H}) &&
                  weights.is_contiguous(), "contiguous F32 weights");
  TORCH_CHECK(tau.scalar_type() == torch::kFloat && tau.is_contiguous() && tau.numel() >= qr, "F32 Q thresholds");
  for (const auto &x : {ids, counts, tasks, packs, outids, outcounts, page_table, starts, ends, error})
    TORCH_CHECK(x.scalar_type() == torch::kInt, "integer paged metadata");
  TORCH_CHECK(ids.dim() == 2 && ids.size(1) == 128 && ids.stride(1) == 1 && ids.stride(0) >= 128 && pool_pages >= 0 &&
                  pool_pages <= ids.size(0), "128-ID pool pages and capacity");
  TORCH_CHECK(page_table.dim() == 2 && page_table.size(0) >= streams && page_table.size(1) > 0 &&
                  page_table.size(1) <= std::numeric_limits<int>::max() && page_table.stride(1) == 1 &&
                  page_table.stride(0) >= page_table.size(1), "stream page table view");
  for (const auto &x : {counts, packs, outcounts, starts, ends, error})
    TORCH_CHECK(x.is_contiguous(), "contiguous scalar/row metadata");
  TORCH_CHECK(counts.numel() >= streams && packs.numel() >= 1 && outcounts.numel() >= qr && starts.numel() >= qr &&
                  ends.numel() >= qr && error.numel() >= qr, "row/count metadata capacity");
  TORCH_CHECK(tasks.dim() == 2 && tasks.size(1) == 2 && tasks.is_contiguous() &&
                  tasks.size(0) <= std::numeric_limits<int>::max(), "contiguous int2 tasks");
  TORCH_CHECK(scores.scalar_type() == torch::kByte && scores.dim() == 2 && outids.dim() == 2 && scores.size(0) >= qr &&
                  outids.size(0) >= qr && scores.size(1) > 0 && outids.size(1) > 0 && scores.stride(1) == 1 &&
                  outids.stride(1) == 1 && scores.stride(0) >= scores.size(1) && outids.stride(0) >= outids.size(1),
              "score/ID output row views");
  TORCH_CHECK(origin >= 0 && origin <= (1 << 20) - k.size(0), "visible global IDs fit int32");
  TORCH_CHECK(outids.size(1) <= (1 << 20), "packed output row capacity fits int32");
  TORCH_CHECK(live_nk.is_cuda() && live_nk.device() == q.device() && live_nk.scalar_type() == torch::kInt32 &&
                  live_nk.is_contiguous() && live_nk.dim() == 1 && live_nk.numel() == 1, "stable device int32[1] live NK");
  TORCH_CHECK(seed >= 0 && seed <= k.size(0) && seed % 256 == 0 && page_table.size(1) >= (k.size(0) - seed + 127) / 128,
              "fixed physical table capacity and seed");
  auto group_tasks = Merged ? tasks : torch::empty_like(tasks);
  auto state = Merged ? packs : torch::zeros({3}, counts.options());
  if constexpr (Merged) {
    TORCH_CHECK(scores.stride(0) % 2 == 0 && packs.numel() == 3 && origin == 0 && qr % 4 == 0 && k.size(0) <= 32768,
                "merged Q4 requires three scheduler words, full groups and local IDs");
  } else {
    filter_groups<CandidateQueries><<<4 * sms, 128, 0, at::cuda::getCurrentCUDAStream()>>>(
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
  auto map = make_map(k.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_UINT8, {128, (cuuint64_t)k.size(0)}, {128}, {128, 1},
                      CU_TENSOR_MAP_SWIZZLE_128B);
  auto fn = exact_v7::exact<BQ, H, CpK, Hint, ErrAhead, MinBlocks, Merged>;
  constexpr int bytes = sizeof(exact_v7::Smem<BQ, H>);
  C10_CUDA_CHECK(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
  fn<<<MinBlocks * sms, 128, bytes, at::cuda::getCurrentCUDAStream()>>>(a, static_cast<const uint8_t *>(k.data_ptr()), map);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
} // namespace exact_v7_host
