// DoSA++ cold recovery extension, built once per head count:
//   recovery_h32: -DDOSA_INDEX_HEADS=32
//   recovery_h64: -DDOSA_INDEX_HEADS=64
//
// One module serves the leaf, hierarchy, publisher and conditional roles, as in
// the validated reference. Every body is head-parameterized through
// DOSA_INDEX_HEADS, so a single translation unit preserves H=32 and H=64.
//
// The exported set is exactly what recovery.py and leaf_runtime.py call:
//   leaf        replay_and_leaf, replay_and_leaf_capacity
//   hierarchy   gather, final_meta, publish
//   publisher   recovered
//   conditional attach_if_any
//
// recovery/replay.cuh (conditional replay: `replay` / `replay_capacity`) is not
// carried: no caller in the Q4 2:2 pipeline invokes it, and recovery.py drives
// conditional execution through attach_if_any with the leaf body. Restoring it is
// a two-line change (include + two m.def) if a caller ever needs it.
#include <torch/extension.h>

#include "recovery/leaf.cuh"        // replay_and_leaf, replay_and_leaf_capacity
#include "recovery/hierarchy.cuh"   // gather, final_meta, publish
#include "recovery/publisher.cuh"   // recovered
#include "recovery/conditional.cuh" // attach_if_any

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.attr("partition_keys") = 4096;
  m.attr("grid_sms_multiplier") = 4;
  m.attr("INDEX_HEADS") = DOSA_INDEX_HEADS;
  m.def("replay_and_leaf", &replay_and_leaf);
  m.def("replay_and_leaf_capacity", &replay_and_leaf_capacity);
  m.def("gather", &dosa_plus_hierarchy::gather);
  m.def("final_meta", &dosa_plus_hierarchy::final_meta);
  m.def("publish", &dosa_plus_hierarchy::publish);
  m.def("recovered", &dosa_plus_publisher::recovered);
  m.def("attach_if_any", &attach_if_any);
}
