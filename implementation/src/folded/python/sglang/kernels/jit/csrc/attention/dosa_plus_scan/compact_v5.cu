#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include "bounded_common_v5.cuh"

namespace {
template<bool Merged>
void compact_v5_std(std::vector<torch::Tensor> streams, torch::Tensor pool, torch::Tensor table,
    torch::Tensor head, torch::Tensor status, torch::Tensor error, torch::Tensor words, torch::Tensor budget,
    int64_t seed, int64_t nk, torch::Tensor starts, torch::Tensor ends, torch::Tensor live,
    torch::Tensor params, torch::Tensor attempted, int64_t query_cap) {
  dosa_next_bounded_common_pages_v5::ScanGuard guard{nullptr, int(nk), int(nk), 0};
  dosa_next_bounded_common::compact_v5<false, Merged>(streams, pool, table, head, status, error, words, budget,
      seed, nk, starts, ends, live, params, attempted, query_cap, guard);
}

void compact_v5_guarded(std::vector<torch::Tensor> streams, torch::Tensor pool, torch::Tensor table,
    torch::Tensor head, torch::Tensor status, torch::Tensor error, torch::Tensor words, torch::Tensor budget,
    int64_t seed, int64_t nk, torch::Tensor starts, torch::Tensor ends, torch::Tensor live,
    torch::Tensor params, torch::Tensor attempted, int64_t query_cap,
    torch::Tensor gain, int64_t inverse_size) {
  TORCH_CHECK(gain.is_cuda() && gain.scalar_type() == torch::kFloat32 && gain.is_contiguous() && gain.numel() >= 2);
  dosa_next_bounded_common_pages_v5::ScanGuard guard{gain.data_ptr<float>(), int(nk), int(inverse_size), 1};
  dosa_next_bounded_common::compact_v5(streams, pool, table, head, status, error, words, budget,
      seed, nk, starts, ends, live, params, attempted, query_cap, guard);
}
void compact_v5_selfzero(std::vector<torch::Tensor> streams, torch::Tensor pool, torch::Tensor table,
    torch::Tensor head, torch::Tensor status, torch::Tensor error, torch::Tensor words, torch::Tensor budget,
    int64_t seed, int64_t nk, torch::Tensor starts, torch::Tensor ends, torch::Tensor live,
    torch::Tensor params, torch::Tensor attempted, int64_t query_cap) {
  dosa_next_bounded_common_pages_v5::ScanGuard guard{nullptr, int(nk), int(nk), 0};
  dosa_next_bounded_common::compact_v5<true>(streams, pool, table, head, status, error, words, budget,
      seed, nk, starts, ends, live, params, attempted, query_cap, guard);
}
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("compact_merged", &compact_v5_std<true>);
  m.def("compact_v5", &compact_v5_std<false>, "compact_v5 (batched page alloc + staged expand, standard)");
  m.def("compact_v5_guarded", &compact_v5_guarded, "compact_v5 with scan-bad guard for zero-memset v7");
  m.def("compact_v5_selfzero", &compact_v5_selfzero, "compact_v5 with sparse in-place self-zeroing of non-zero uint4 words");
}
