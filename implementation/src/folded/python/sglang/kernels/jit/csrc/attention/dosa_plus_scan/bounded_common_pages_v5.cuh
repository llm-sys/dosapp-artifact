#pragma once
// Unified v4 Track A: compact_v5 (batched page allocation + SMEM local count/table tracking
// + 32 KiB SMEM staged expansion eliminating binary search & __fns + optional scan-bad guard).
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cub/block/block_scan.cuh>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include "bounded_common_pages_v4.cuh"

namespace dosa_next_bounded_common_pages_v5 {
using namespace dosa_next_bounded_common_pages;

struct ScanGuard {
  const float* gain;
  int capacity;
  int inverse_size;
  int enabled;
};

__device__ __forceinline__ bool v7_scan_inputs_bad(int live, const float* gain, int capacity, int inverse_size) {
  const float m = __ldg(gain);
  return live < 12288 || live > capacity || live > inverse_size ||
         __ldg(reinterpret_cast<const unsigned*>(gain) + 1) != 0u ||
         !isfinite(m) || m < 0.f || m > FLT_MAX / 33554432.f;
}

constexpr int kStage = 8192;

// One short-window row group owns a fixed slice of the existing page pool.
// Preserve per-query caps and the original logical solo/common counts. Inside
// the common visibility interval any hit belongs to all four rows. Outside
// that interval each hit belongs only to its original capped rows.
template<int rounds>
__global__ void __launch_bounds__(256, 4) compact_merged_q4(
    const __grid_constant__ PagedArgs a, const int* budget, int seed, const int* starts,
    const int* ends, const int* live_nk, int* counts, int* state) {
  // Each warp compacts disjoint 1024-key slices.
  constexpr unsigned full = 0xffffffffu;
  __shared__ int stage[8][1024], offsets[8 * rounds + 1], logical_counts[5];
  const int g = blockIdx.x, t = threadIdx.x, nk = *live_nk;
  const int warp = t >> 5, lane = t & 31;
  const int family = budget[g];
  if (t < 5) logical_counts[t] = 0;
  if (t == 0) {
    counts[g] = 0;
    if (g == 0) state[2] = 32;  // 32 packets per exact job
  }
  if (nk < seed || nk > a.nk || !(family == 14 || family == 16 || family == 20)) {
    if (t == 0) page_error(a, g, true, 2);
    return;
  }
  const int lo = max(max(starts[g*4], starts[g*4+1]), max(starts[g*4+2], starts[g*4+3]));
  const int hi = min(min(ends[g*4], ends[g*4+1]), min(ends[g*4+2], ends[g*4+3]));
  const int words = (nk - seed + 31) / 32, pages = (nk - seed + 127) / 128;
  const uint4* src = reinterpret_cast<const uint4*>(a.words) + int64_t(g) * a.word_count;
  int* dst = a.pool + int64_t(g) * pages * 128;
  uint4 raw[rounds];
  unsigned bits[rounds];
  int before[rounds];
  #pragma unroll
  for (int j = 0; j < rounds; ++j) {
    const int w = j * 256 + t;
    raw[j] = w < words ? src[w] : make_uint4(0, 0, 0, 0);
    const int rem = nk - seed - 32 * w;
    const unsigned tail = rem >= 32 ? ~0u : (rem <= 0 ? 0u : (1u << rem) - 1u);
    bits[j] = (raw[j].x | raw[j].y | raw[j].z | raw[j].w) & tail;
    const int num = __popc(bits[j]);
    int inclusive = num;
    #pragma unroll
    for (int d = 1; d < 32; d *= 2) {
      int v = __shfl_up_sync(full, inclusive, d);
      if (lane >= d) inclusive += v;
    }
    before[j] = inclusive - num;
    if (lane == 31) offsets[j * 8 + warp + 1] = inclusive;
  }
  __syncthreads();
  if (warp == 0) {
    int prefix = 0;
    #pragma unroll
    for (int base = 0; base < 8 * rounds; base += 32) {
      const int idx = base + lane + 1;
      int sum = idx <= 8 * rounds ? offsets[idx] : 0;
      #pragma unroll
      for (int d = 1; d < 32; d *= 2) {
        int v = __shfl_up_sync(full, sum, d);
        if (lane >= d) sum += v;
      }
      if (idx <= 8 * rounds) offsets[idx] = prefix + sum;
      prefix += __shfl_sync(full, sum, 31);
    }
    if (!lane) offsets[0] = 0;
  }
  __syncthreads();

  #pragma unroll
  for (int j = 0; j < rounds; ++j) {
    const int part = j * 8 + warp;
    const int base = offsets[part], stop = offsets[part + 1];
    if (base == stop) continue;
    const int key = seed + 32 * (j * 256 + t);
    const unsigned lower = lo <= key ? ~0u : (lo >= key+32 ? 0u : (~0u << (lo-key)));
    const unsigned upper = hi >= key+32 ? ~0u : (hi <= key ? 0u : ((1u << (hi-key))-1));
    const unsigned all = bits[j] & lower & upper, partial = bits[j] & ~all;
    int off = before[j];
    for (unsigned v = all; v; v &= v - 1)
      stage[warp][off++] = (key + __ffs(v) - 1) | (15 << 20);
    if (partial) {
      // Only words straddling unequal visibility intervals contribute
      // solo keys. The fifth tally counts distinct non-common keys.
      const uint4 r = raw[j];
      atomicAdd(logical_counts + 0, __popc(r.x & partial));
      atomicAdd(logical_counts + 1, __popc(r.y & partial));
      atomicAdd(logical_counts + 2, __popc(r.z & partial));
      atomicAdd(logical_counts + 3, __popc(r.w & partial));
      atomicAdd(logical_counts + 4, __popc(partial));
      for (unsigned v = partial; v; v &= v - 1) {
        const int b = __ffs(v) - 1, id = key + b;
        const int m = ((r.x >> b) & 1u) | (((r.y >> b) & 1u) << 1) |
                      (((r.z >> b) & 1u) << 2) | (((r.w >> b) & 1u) << 3);
        #pragma unroll
        for (int q = 0; q < 4; ++q)
          if ((m & (1 << q)) && (id < starts[4*g+q] || id >= ends[4*g+q]))
            atomicOr(a.error + 4*g+q, 1);
        stage[warp][off++] = id | (m << 20);
      }
    }
    __syncwarp();
    for (int i = lane; i < stop - base; i += 32) dst[base+i] = stage[warp][i];
    __syncwarp();
  }
  __syncthreads();
  if (t < 4) a.solo_counts[4*g+t] = logical_counts[t];
  if (t == 0) {
    const int n = offsets[8 * rounds];
    const int shared_keys = n - logical_counts[4];
    a.common_counts[g] = shared_keys;
    counts[g] = n;
    int single = 0, membership = 0;
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
      single += (logical_counts[q] + 127) / 128;
      if (logical_counts[q]) membership |= 1 << q;
    }
    const int common = (shared_keys + 127) / 128;
    a.table[int64_t(a.nq+g) * a.table_stride] = membership | (common ? 16 : 0);
    atomicAdd(a.solo_n, single);
    atomicAdd(a.common_n, common);
    atomicAdd(a.head, single + common);
    // Each job can fit the existing v7/v10 local array of 32 page entries.
    const int jobs = (n + 4095) / 4096;
    if (jobs) {
      const int at = atomicAdd(state, jobs);
      for (int j = 0; j < jobs; ++j) a.common_tasks[at+j] = make_int2(g, j * 4096);
    }
  }
}

template <bool SelfZero = false>
__global__ void __launch_bounds__(256, 4) compact_words_live_nk_v5(
    const __grid_constant__ PagedArgs capacity, const int* budget, int seed, const int* starts,
    const int* ends, const int* live_nk, const __grid_constant__ ScanGuard guard) {
  using Scan = cub::BlockScan<int, 256>;
  __shared__ typename Scan::TempStorage scan;
  __shared__ int aggregate, base, valid, first_page, page_count, pages[513], stage[kStage];
  __shared__ int epoch_nk, skip_all, run_count[5], last_packet[5], last_value[5];
  __shared__ int al_reuse, al_page0, al_task0, al_n_ok;
  const int t = threadIdx.x, row = blockIdx.y;

  if (t == 0) {
    epoch_nk = live_nk[0];
    skip_all = (guard.enabled && guard.gain != nullptr)
                   ? int(v7_scan_inputs_bad(epoch_nk, guard.gain, guard.capacity, guard.inverse_size))
                   : 0;
    if (capacity.word_count > 0 && !skip_all) {
      const uint4* r = reinterpret_cast<const uint4*>(capacity.words) + int64_t(row) * capacity.word_count;
      l2_prefetch_bulk(r, 16u * min(2048, capacity.word_count));
      if (capacity.word_count > 2048)
        l2_prefetch_bulk(r + 2048, 16u * min(2048, capacity.word_count - 2048));
    }
  }
  if (t < 5) {
    run_count[t] = 0;
    last_packet[t] = -2;
    last_value[t] = -1;
  }
  __syncthreads();

  if (epoch_nk < seed || epoch_nk > capacity.nk) {
    if (t == 0) page_error(capacity, row, true, 2);
    return;
  }
  PagedArgs a = capacity;
  a.nk = epoch_nk;
  a.max_records = epoch_nk - seed;
  a.columns = (a.max_records + 127) / 128;
  const int active_words = (a.max_records + 31) / 32;
  const int family = budget[row];
  if (!(family == 14 || family == 16 || family == 20)) {
    if (t == 0) page_error(a, row, true, 2);
    return;
  }
  if (skip_all) return;

  const int lo = max(max(starts[row * 4], starts[row * 4 + 1]), max(starts[row * 4 + 2], starts[row * 4 + 3]));
  const int hi = min(min(ends[row * 4], ends[row * 4 + 1]), min(ends[row * 4 + 2], ends[row * 4 + 3]));

  for (int first_tile = 0; first_tile < active_words; first_tile += 2048) {
    if (t == 0) {
      const int nx = first_tile + 4096;
      if (nx < active_words)
        l2_prefetch_bulk(reinterpret_cast<const uint4*>(a.words) + int64_t(row) * a.word_count + nx,
                         16u * min(2048, active_words - nx));
    }
    const int first_word = first_tile + t;
    uint4 packed[8];
    unsigned common[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int word = first_word + j * 256;
      const bool in_w = (word < active_words);
      uint4 raw = in_w ? reinterpret_cast<const uint4*>(a.words)[int64_t(row) * a.word_count + word]
                       : make_uint4(0, 0, 0, 0);
      if constexpr (SelfZero) {
        if (in_w && ((raw.x | raw.y | raw.z | raw.w) != 0u)) {
          reinterpret_cast<uint4*>(a.words)[int64_t(row) * a.word_count + word] = make_uint4(0, 0, 0, 0);
        }
      }
      packed[j] = raw;
      const int key = seed + word * 32;
      const int remaining = a.nk - key;
      const unsigned tail = remaining >= 32 ? 0xffffffffu : (remaining <= 0 ? 0u : ((1u << remaining) - 1u));
      packed[j].x &= tail; packed[j].y &= tail; packed[j].z &= tail; packed[j].w &= tail;
      const int left = max(lo - key, 0), right = hi - key;
      const unsigned lower = left >= 32 ? 0u : (0xffffffffu << min(left, 31));
      const unsigned upper = right >= 32 ? 0xffffffffu : (right <= 0 ? 0u : ((1u << min(right, 31)) - 1u));
      common[j] = (packed[j].x | packed[j].y | packed[j].z | packed[j].w) & lower & upper;
    }
    const int tile_begin = seed + 32 * first_tile;
    const int tile_end = min(a.nk, tile_begin + 32 * 2048);
    const bool inside_intersection = (lo <= tile_begin && tile_end <= hi);

    #pragma unroll
    for (int stream = 0; stream < 5; ++stream) {
      if (stream < 4 && inside_intersection) continue;
      const bool is_common = (stream == 4);
      const int output_row = is_common ? row : (row * 4 + stream);
      unsigned mask[8];
      int n = 0, offset, total;
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        const unsigned value = (stream == 0) ? packed[j].x : (stream == 1) ? packed[j].y : (stream == 2) ? packed[j].z : packed[j].w;
        mask[j] = is_common ? common[j] : (value & ~common[j]);
        n += __popc(mask[j]);
      }
      Scan(scan).ExclusiveSum(n, offset, total);
      if (t == 0) {
        aggregate = total;
        valid = 0; page_count = 0; al_reuse = 0; al_page0 = -1; al_task0 = -1; al_n_ok = 0;
        if (total > 0) {
          base = run_count[stream];
          run_count[stream] = base + total;
          if (base < 0 || base >= a.max_records) {
            page_error(a, output_row, is_common, 2);
          } else {
            valid = min(total, a.max_records - base);
            if (valid < total) page_error(a, output_row, is_common, 2);
            first_page = base / 128;
            page_count = (base + valid - 1) / 128 - first_page + 1;
            if (page_count > 513 || first_page < 0 || first_page + page_count > a.columns) {
              page_error(a, output_row, is_common, 2);
              valid = 0; page_count = 0;
            } else {
              const int reuse = (first_page == last_packet[stream]) ? 1 : 0;
              al_reuse = reuse;
              if (reuse) pages[0] = last_value[stream];
              const int n_new = page_count - reuse;
              if (n_new > 0) {
                const int p0 = atomicAdd(a.head, n_new);
                const int cap = is_common ? a.common_task_cap : a.solo_task_cap;
                const int p_ok = (p0 >= 0 && p0 < a.pages) ? min(n_new, a.pages - p0) : 0;
                if (p_ok < n_new) page_error(a, output_row, is_common, 1);
                int t0 = 0, ok = 0;
                if (p_ok > 0) {
                  t0 = atomicAdd(is_common ? a.common_n : a.solo_n, p_ok);
                  ok = (t0 >= 0 && t0 < cap) ? min(p_ok, cap - t0) : 0;
                  if (ok < p_ok) page_error(a, output_row, is_common, 2);
                }
                al_page0 = p0; al_task0 = t0; al_n_ok = ok;
              }
            }
          }
        }
      }
      // Overlap stage fill for first chunk [0, min(aggregate, kStage)) BEFORE barrier!
      if (n > 0 && offset < kStage) {
        int pos = offset;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
          unsigned m = mask[j];
          const int word_base = seed + (first_tile + t + j * 256) * 32;
          while (m && pos < kStage) {
            const int b = __ffs(m) - 1;
            m &= m - 1u;
            stage[pos++] = word_base + b;
          }
        }
      }
      __syncthreads();
      if (!aggregate) continue;

      // Parallel page-table & task publishing for newly allocated pages
      const int n_new = page_count - al_reuse;
      const int table_row = is_common ? (a.nq + output_row) : output_row;
      int* trow = a.table + int64_t(table_row) * a.table_stride;
      int2* tbuf = is_common ? a.common_tasks : a.solo_tasks;
      for (int k = t; k < n_new; k += 256) {
        const int pkt = first_page + al_reuse + k;
        if (k < al_n_ok) {
          const int pg = al_page0 + k;
          tbuf[al_task0 + k] = make_int2(output_row, pkt * 128);
          publish_owned_page(trow + pkt, pg);
          pages[al_reuse + k] = pg;
        } else {
          publish_owned_page(trow + pkt, -3);
          pages[al_reuse + k] = -1;
        }
      }
      __syncthreads();
      if (t == 0 && page_count > 0) {
        last_packet[stream] = first_page + page_count - 1;
        last_value[stream] = pages[page_count - 1];
      }

      // Flush chunk 0 from stage directly to pool (coalesced!)
      const int lim0 = min(valid, kStage);
      for (int rank = t; rank < lim0; rank += 256) {
        const int64_t pos = int64_t(base) + rank;
        const int pg = pages[pos / 128 - first_page];
        if (pg >= 0 && pg < a.pages) a.pool[int64_t(pg) * 128 + (pos & 127)] = stage[rank];
      }
      // Handle rare dense tiles with valid > kStage in kStage slices
      for (int c0 = kStage; c0 < valid; c0 += kStage) {
        __syncthreads();
        const int c1 = min(valid, c0 + kStage);
        if (n > 0 && offset + n > c0 && offset < c1) {
          int pos = offset;
          #pragma unroll
          for (int j = 0; j < 8; ++j) {
            unsigned m = mask[j];
            const int word_base = seed + (first_tile + t + j * 256) * 32;
            while (m && pos < c1) {
              const int b = __ffs(m) - 1;
              m &= m - 1u;
              if (pos >= c0) stage[pos - c0] = word_base + b;
              ++pos;
            }
          }
        }
        __syncthreads();
        const int clen = c1 - c0;
        for (int r = t; r < clen; r += 256) {
          const int64_t pos = int64_t(base) + c0 + r;
          const int pg = pages[pos / 128 - first_page];
          if (pg >= 0 && pg < a.pages) a.pool[int64_t(pg) * 128 + (pos & 127)] = stage[r];
        }
      }
      __syncthreads();
    }
  }
  // Flush final per-stream counts ONCE at kernel exit (zero atomicAdd contention!)
  if (t < 5 && run_count[t] > 0) {
    if (t == 4) a.common_counts[row] = run_count[4];
    else a.solo_counts[row * 4 + t] = run_count[t];
  }
}

}  // namespace dosa_next_bounded_common_pages_v5
