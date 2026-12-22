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
