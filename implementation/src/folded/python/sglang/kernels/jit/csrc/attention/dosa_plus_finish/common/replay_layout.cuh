#pragma once
#include <torch/extension.h>

namespace dosa_replay_layout {
// A null pointer is the legacy actual-view ABI. The capacity ABI supplies a
// stable device scalar whose value is ordered before every recovery launch.
inline const int* logical_pointer(const torch::Tensor& owner,
                                  const torch::Tensor& logical_nk) {
  if (!logical_nk.defined()) return nullptr;
  TORCH_CHECK(logical_nk.is_cuda() && logical_nk.device() == owner.device() &&
              logical_nk.scalar_type() == torch::kInt32 &&
              logical_nk.dim() == 1 && logical_nk.numel() == 1 &&
              logical_nk.is_contiguous(), "logical_nk must be CUDA int32[1]");
  return logical_nk.data_ptr<int>();
}

__device__ __forceinline__ int logical_extent(const int* logical_nk,
                                             int storage_capacity) {
  return logical_nk ? *logical_nk : storage_capacity;
}

__device__ __forceinline__ bool valid_interval(int begin, int end,
                                              int logical_nk,
                                              int storage_capacity) {
  return logical_nk >= 0 && logical_nk <= storage_capacity &&
         begin >= 0 && begin <= end && end <= logical_nk;
}
}  // namespace dosa_replay_layout
