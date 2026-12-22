// DoSA++ exact completion (normal path), built once per head count:
//   finish_h32: -DDOSA_INDEX_HEADS=32
//   finish_h64: -DDOSA_INDEX_HEADS=64
//
// Exports:
//   exact_merged   H=32/64 -> exact_v10_q4h64_v3::run<6, true, true>
//   exact_common   H=32 -> exact_v7_host::run<4, 32, true, 0, false>
//                  H=64 -> exact_v10_q4h64_v3::run<4, true>
//   exact_solo     exact_v7_host::run<1, DOSA_INDEX_HEADS, true, 0, false, 6>
//   select_dense5  dosa_plus_selector::select_dense5
//   complete_fused dosa_plus_boundary::complete_h32<true>
//
// Headers not included here are intentionally absent from the tree:
//   seed/seed.cuh, live_nk/exact_paged_live.cuh, live_nk/record5_live.cuh.
// Their only exports were prepare5/finish5/validate_seed5_live_nk and the
// record5 fallback completion, none of which the Q4 2:2 pipeline calls; the
// exact paths above cover solo and common completion for both head counts.
#include <torch/extension.h>

#include "live_nk/paged_score_access_live.cuh"  // shared access meta/args, filter_groups
#include "selector/short_topk.cuh"
#include "selector/integer.cuh"                 // select_dense5
#include "post/boundary.cuh"                    // complete_h32<true>
#include "exact/exact_v7.cuh"                   // solo (BQ=1) and H=32 common (BQ=4)
#include "exact/exact_v10_q4h64_v3.cuh"         // Q4 merged and H64 common

namespace {
template<bool Merged>
void exact_common(torch::Tensor q, torch::Tensor k, torch::Tensor scale, torch::Tensor weights, torch::Tensor tau,
                  torch::Tensor ids, torch::Tensor counts, torch::Tensor tasks, torch::Tensor packs,
                  torch::Tensor scores, torch::Tensor outids, torch::Tensor outcounts, int64_t origin, int64_t sms,
                  torch::Tensor page_table, int64_t pool_pages, torch::Tensor starts, torch::Tensor ends,
                  torch::Tensor error, torch::Tensor live_nk, int64_t seed) {
  if constexpr (DOSA_INDEX_HEADS == 64 || Merged) {
    exact_v10_q4h64_v3::run<Merged ? 6 : 4, true, Merged>(
        q, k, scale, weights, tau, ids, counts, tasks, packs, scores, outids, outcounts,
        origin, sms, page_table, pool_pages, starts, ends, error, live_nk, seed);
  } else {
    exact_v7_host::run<4, 32, true, 0, false, 4>(
        q, k, scale, weights, tau, ids, counts, tasks, packs, scores, outids, outcounts,
        origin, sms, page_table, pool_pages, starts, ends, error, live_nk, seed);
  }
}

void exact_solo(torch::Tensor q, torch::Tensor k, torch::Tensor scale, torch::Tensor weights, torch::Tensor tau,
                torch::Tensor ids, torch::Tensor counts, torch::Tensor tasks, torch::Tensor packs,
                torch::Tensor scores, torch::Tensor outids, torch::Tensor outcounts, int64_t origin, int64_t sms,
                torch::Tensor page_table, int64_t pool_pages, torch::Tensor starts, torch::Tensor ends,
                torch::Tensor error, torch::Tensor live_nk, int64_t seed) {
  exact_v7_host::run<1, DOSA_INDEX_HEADS, true, 0, false, 6>(q, k, scale, weights, tau, ids, counts, tasks, packs,
                                                             scores, outids, outcounts, origin, sms, page_table,
                                                             pool_pages, starts, ends, error, live_nk, seed);
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.attr("RECORD_BYTES") = 5;
  m.attr("SCORE_BITS") = 20;
  m.attr("edge_capacity") = 256;
  m.attr("INDEX_HEADS") = DOSA_INDEX_HEADS;
  m.def("exact_common", &exact_common<false>);
  m.def("short_scatter", &short_select::scatter);
  m.def("short_topk", &short_select::launch);
  m.def("exact_merged", &exact_common<true>);
  m.def("exact_solo", &exact_solo);
  m.def("select_dense5", &dosa_plus_selector::select_dense5);
  m.def("complete_fused", &dosa_plus_boundary::complete_h32<true>);
}
