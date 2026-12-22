#pragma once
// Unified v4 Track A: K1 (v7_tile_meta) + K2 (v7_prezero) eliminating 4.29 GB keep_words memset32
// and precomputing scan v7a per-tile metadata + first_elig_tile off scheduler 0.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <climits>
#include <cstdint>

namespace uni_v4_meta {

struct TileMetaArgs {
  const int64_t* inverse;
  const int* live_nk;
  int capacity;
  int inverse_size;
  int* phys32;
  uint4* kmeta;
  int* special_list;
  int* special_count;
  int* first_elig_tile;
};

__global__ void __launch_bounds__(256) v7_init_and_tile_meta(const __grid_constant__ TileMetaArgs a) {
  const int live = __ldg(a.live_nk);
  if (live < 12288 || live > a.capacity || live > a.inverse_size) return;
  const int lane = threadIdx.x & 31, ql = lane & 7;
  const int tiles = (live + 127) / 128;
  for (int tile = (blockIdx.x * blockDim.x + threadIdx.x) >> 5; tile < tiles;
       tile += (gridDim.x * blockDim.x) >> 5) {
    const int lf = tile * 128 + lane * 4;
    int p[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j)
      p[j] = (lf + j < live) ? int(__ldg(a.inverse + lf + j)) : a.capacity;
    unsigned id4 = 0, sc4 = 0, el4 = 0;
    bool contiguous = true;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int l = lf + j;
      const unsigned bit = 1u << j;
      contiguous &= (p[j] == l || p[j] < 12288) && (l < live);
      if (p[j] == l) id4 |= bit;
      else if (p[j] >= 12288) sc4 |= bit;
      if (l < live && p[j] >= 12288) el4 |= bit;
    }
    contiguous = __all_sync(0xffffffffu, contiguous);
    unsigned id = id4 << (ql * 4), sc = sc4 << (ql * 4), el = el4 << (ql * 4);
    #pragma unroll
    for (int d = 1; d <= 4; d <<= 1) {
      id |= __shfl_xor_sync(0xffffffffu, id, d);
      sc |= __shfl_xor_sync(0xffffffffu, sc, d);
      el |= __shfl_xor_sync(0xffffffffu, el, d);
    }
    reinterpret_cast<int4*>(a.phys32)[tile * 32 + lane] = make_int4(p[0], p[1], p[2], p[3]);
    if (__any_sync(0xffffffffu, el != 0u) && lane == 0) atomicMin(a.first_elig_tile, tile);
    if (ql == 0) {
      const int kw = lane >> 3, LF = tile * 128 + kw * 32;
      a.kmeta[tile * 4 + kw] = make_uint4(id, sc, el, contiguous ? 1u : 0u);
      if (LF >= 12288 && LF < live && !(id == 0xffffffffu && el == 0xffffffffu))
        a.special_list[atomicAdd(a.special_count, 1)] = (LF - 12288) >> 5;
    }
  }
}

__global__ void __launch_bounds__(256) v7_prezero(
    unsigned* words, int nwords, const int* special_list, const int* special_count,
    const int* ends, const int* live_nk, int rows, int capacity, int inverse_size, int full_threshold) {
  const int live = __ldg(live_nk);
  if (live < 12288 || live > capacity || live > inverse_size) return;
  const int live_words = (live - 12288 + 31) >> 5;
  const int quads = rows >> 2;
  const int n = __ldg(special_count);
  uint4* w4 = reinterpret_cast<uint4*>(words);
  const unsigned gt = blockIdx.x * blockDim.x + threadIdx.x;
  const unsigned gs = gridDim.x * blockDim.x;
  if (n > full_threshold) {
    for (int g = 0; g < quads; ++g)
      for (unsigned w = gt; w < unsigned(live_words); w += gs)
        w4[int64_t(g) * nwords + w] = make_uint4(0u, 0u, 0u, 0u);
  } else {
    for (unsigned i = gt; i < unsigned(n) * unsigned(quads); i += gs) {
      const unsigned k = i / unsigned(quads), g = i % unsigned(quads);
      w4[int64_t(g) * nwords + __ldg(special_list + k)] = make_uint4(0u, 0u, 0u, 0u);
    }
  }
  for (unsigned i = gt; i < unsigned(rows) * 3u; i += gs) {
    const int q = int(i / 3u), s = int(i % 3u), e = __ldg(ends + q);
    const int B = (s + 1) * e / 4;
    if (B > 12288 && ((B - 12288) & 31)) {
      const int w = (B - 12288) >> 5;
      if (w < live_words) words[(int64_t(q >> 2) * nwords + w) * 4 + (q & 3)] = 0u;
    }
  }
}

__global__ void v7_reset_meta_scalars(int* special_count, int* first_elig_tile) {
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    special_count[0] = 0;
    first_elig_tile[0] = INT_MAX;
  }
}

}  // namespace uni_v4_meta
