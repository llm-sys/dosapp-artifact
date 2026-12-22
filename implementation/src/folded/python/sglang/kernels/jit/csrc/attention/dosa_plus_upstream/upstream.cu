// DoSA++ upstream SM100 extension (default FMA semantics).
//
// Exports the active non-FMA-sensitive upstream kernels. The focus/segment
// kernels that were validated with -fmad=false live in upstream_nofmad.cu.
//
// Every device body below is included verbatim from its header; only the module
// bindings are authored here.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>

#include "prologue.cuh"        // refresh_ordered, inv_and_key_health, merge_seed_error
#include "focus_pack_v2.cuh"   // focus_pack_v2
#include "rank_pack_v2.cuh"    // rank_pack_v2a/v2b, clear_live_table_v2
#include "v7_meta_prezero.cuh" // v7_tile_meta (uni_v4_meta device kernels)
#include "seed5_v4.cuh"        // seed5_v4  (H=32)
#include "seed5_v2r.cuh"       // seed5_v2r (H=64)

// ---------------------------------------------------------------------------
// v7_tile_meta host launcher (from cuda_active/v7_meta_ext.cu)
// ---------------------------------------------------------------------------
namespace dosa_upstream_host {
using namespace uni_v4_meta;

inline void launch_v7_tile_meta(torch::Tensor inverse, torch::Tensor live_nk, int64_t capacity,
                                torch::Tensor phys32, torch::Tensor kmeta,
                                torch::Tensor special_list, torch::Tensor special_count,
                                torch::Tensor first_elig_tile, int64_t sms) {
  c10::cuda::CUDAGuard guard(inverse.device());
  auto stream = at::cuda::getCurrentCUDAStream();
  v7_reset_meta_scalars<<<1, 1, 0, stream>>>(special_count.data_ptr<int>(), first_elig_tile.data_ptr<int>());
  TileMetaArgs a{
      inverse.data_ptr<int64_t>(), live_nk.data_ptr<int>(), int(capacity), int(inverse.numel()),
      phys32.data_ptr<int>(), reinterpret_cast<uint4*>(kmeta.data_ptr<int>()),
      special_list.data_ptr<int>(), special_count.data_ptr<int>(), first_elig_tile.data_ptr<int>(),
  };
  int grid = int(std::min<int64_t>(std::max<int64_t>(sms * 4, 1), 1024));
  v7_init_and_tile_meta<<<grid, 256, 0, stream>>>(a);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
}  // namespace dosa_upstream_host

// Free-function bindings (rank_pack_v2 has a defaulted zero_words argument).
namespace {
void rank_pack_v2b(torch::Tensor s, torch::Tensor sid, torch::Tensor st, torch::Tensor en, torch::Tensor lnk,
    torch::Tensor tau, torch::Tensor gf, torch::Tensor gs, torch::Tensor lf, torch::Tensor ls,
    torch::Tensor sf, torch::Tensor stau, torch::Tensor kw, int64_t r, int64_t sp, int64_t tk, int64_t cap) {
  uni_v3_rank_pack::launch_rank_pack_v2(s, sid, st, en, lnk, tau, gf, gs, lf, ls, sf, stau, kw, r, sp, tk, cap, true);
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("refresh_ordered", &dosa_prologue::launch_refresh_ordered);
  m.def("refresh_paged", &dosa_prologue::launch_refresh_paged);
  m.def("clear_live_table_v2", &uni_v3_rank_pack::launch_clear_live_table_v2<true>);
  m.def("clear_merged_counters", &uni_v3_rank_pack::launch_clear_live_table_v2<false>);
  m.def("inv_and_key_health", &dosa_prologue::launch_inv_and_key_health);
  m.def("merge_seed_error", &dosa_prologue::launch_merge_seed_error);
  m.def("focus_pack_v2", &uni_v3_focus::launch_focus_pack_v2);
  m.def("rank_pack_v2b", &rank_pack_v2b);
  m.def("v7_tile_meta", &dosa_upstream_host::launch_v7_tile_meta);
  m.def("seed5_v4", &uni_v4_seed5::launch_seed5_v4<false>);
  m.def("seed_fp32", &uni_v4_seed5::launch_seed5_v4<true>);
  m.def("seed5_v2r", &o6_seed5::launch_seed5_v2r);
}
