// DoSA++ upstream SM100 extension compiled with -fmad=false.
//
// global_focus_fused / local_focus_fused / grouped_segment_sm100 were validated
// bit-exact against their Triton references only with FMA contraction disabled
// (see the header comments: "--ftz=false -fmad=false"). build.py compiles this
// translation unit with exactly those flags; do not move these bindings into
// upstream.cu.
//
// Namespaces: uni_v5_sm100 (global/local focus, which includes the local header),
// gseg_sm100 + ::launch_grouped_segment_sm100 (grouped segment). Both import
// uni_v3_ptx from tma_helpers.cuh; each header's private helpers stay inside its
// own namespace, so the three launchers coexist in one translation unit.
#include <torch/extension.h>

#include "global_focus_fused_v2_sm100.cuh"  // also includes local_focus_fused_v2_sm100.cuh
#include "grouped_segment_sm100_v2.cuh"

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("global_focus_fused", &uni_v5_sm100::launch_global_focus_fused_v2);
  m.def("local_focus_fused", &uni_v5_sm100::launch_local_focus_fused_v2);
  m.def("grouped_segment_sm100", &launch_grouped_segment_sm100);
}
