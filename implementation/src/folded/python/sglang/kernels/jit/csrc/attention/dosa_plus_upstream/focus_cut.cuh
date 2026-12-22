#pragma once
#include "tma_helpers.cuh"

namespace uni_v3_ptx {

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

// Each lane owns 16 of the 512 samples. Zero denotes a nonfinite sample,
// strictly smaller than every finite f32_ord key, including signed zero.
// Merge only the first ceil(valid / 50) entries, at most 11. A warp round
// consumes one head per matching lane. Ties further down a lane reappear
// in the next round. Callers include *all* original scores >= the cutoff.
__device__ __forceinline__ float focus_cut_512(uint32_t (&keys)[16], int valid) {
  constexpr unsigned full = 0xffffffffu;
  constexpr int max_rank = (512 + 49) / 50;
  if (valid == 0) return -INFINITY;
  sort16_desc(keys);
  int rank = (valid + 49) / 50;
  uint32_t best;
#pragma unroll 1
  do {
    best = __reduce_max_sync(full, keys[0]);
    const bool take = keys[0] == best;
    rank -= __popc(__ballot_sync(full, take));
    if (rank <= 0) break;
#pragma unroll
    for (int j = 0; j < max_rank - 1; ++j)
      keys[j] = take ? keys[j + 1] : keys[j];
  } while (true);
  return ord_f32(best);
}

}  // namespace uni_v3_ptx
