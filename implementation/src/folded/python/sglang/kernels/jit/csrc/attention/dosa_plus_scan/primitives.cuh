#pragma once
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <cuda_fp8.h>
#include <deep_gemm/common/tma_copy.cuh>
#include <deep_gemm/impls/sm100_mqa_logits.cuh>
namespace dosa_next_h4_tensor_types { using torch::Tensor; }
inline CUtensorMap dosa_next_h4_make_map(void *pointer, CUtensorMapDataType dtype,
                            std::initializer_list<cuuint64_t> dimensions,
                            std::initializer_list<cuuint64_t> strides,
                            std::initializer_list<cuuint32_t> box,
                            CUtensorMapSwizzle swizzle) {
  CUtensorMap map;
  const cuuint32_t element_strides[3] = {1, 1, 1};
  const CUresult result = cuTensorMapEncodeTiled(
      &map, dtype, dimensions.size(), pointer, dimensions.begin(),
      strides.begin(), box.begin(), element_strides,
      CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle,
      CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(result == CUDA_SUCCESS,
              "cuTensorMapEncodeTiled failed: ", result);
  return map;
}
inline cuuint64_t dosa_next_h4_scale_row_stride(int64_t nk){
  return (static_cast<cuuint64_t>(nk)*sizeof(float)+15)&~cuuint64_t(15);
}
#ifdef DOSA_FEW_NAMESPACE
namespace DOSA_FEW_NAMESPACE {
#else
namespace dosa_next_h4 {
#endif
using namespace dosa_next_h4_tensor_types;
using Barrier=cutlass::arch::ClusterTransactionBarrier;
template<int Count>__device__ __forceinline__ void load_tmem(const uint32_t address,float*out){
 using Loader=std::conditional_t<Count==64,cute::SM100_TMEM_LOAD_32dp32b64x,
              std::conditional_t<Count==32,cute::SM100_TMEM_LOAD_32dp32b32x,
              std::conditional_t<Count==16,cute::SM100_TMEM_LOAD_32dp32b16x,
              std::conditional_t<Count==8,cute::SM100_TMEM_LOAD_32dp32b8x,
              std::conditional_t<Count==4,cute::SM100_TMEM_LOAD_32dp32b4x,cute::SM100_TMEM_LOAD_32dp32b2x>>>>>;
 [&]<size_t...I>(cute::index_sequence<I...>){Loader::copy(address,reinterpret_cast<uint32_t*>(out)[I]...);}(cute::make_index_sequence<Count>{});
}
}
