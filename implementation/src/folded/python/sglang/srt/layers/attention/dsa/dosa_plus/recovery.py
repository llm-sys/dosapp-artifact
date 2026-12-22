"""Conditional exact recovery for failed rows (H=32 and H=64); zero CPU status readback.

Adapted from ``refs/dosa_plus/recovery.py``. A host class mixes in
:class:`Recovery` and provides the attributes listed below; the head-specific
``recovery_h32``/``recovery_h64`` extension is passed as ``conditional`` (it
also serves as ``publisher`` and ``leaf_producer``).

* Eager mode: ``if bool(core.error.any()): core.recovery_body()``.
* Graph mode: :meth:`prepare_cold_graph` captures ``recovery_body`` once as a
  child graph plus a ``dispatch_graph`` that runs it only when any
  ``error[row] != 0`` (``conditional.attach_if_any``). Inside an outer capture
  the host calls :meth:`attach_conditional`; outside it replays
  ``dispatch_graph``.

Graph leases retain their operands and owned streams until completion.

Required host attributes: ``rows``, ``replay_batch``, ``error``, ``order``,
``output``, ``w``, ``starts``, ``ends``, ``replay_scores``, ``replay_counts``,
``replay_work``, ``cold_runs``, ``cold_args``, ``call_signature``,
``recovery_logical_nk``, ``leaf_selectors``, ``leaf_producer``,
``publisher``, ``conditional`` and the cold-graph bookkeeping fields
initialised by :meth:`init_recovery_state`.
"""

from __future__ import annotations

import torch

from .leaf_runtime import FusedLeafReplayFI
from .private_capture import capture_preserving_host_cache, new_capture_graph, new_capture_stream

__all__ = ["Recovery", "build_leaf_selectors"]

REPLAY_BATCH = 512


def build_leaf_selectors(rows: int, nk: int, device, module, *, scratch=None) -> dict:
    """One :class:`FusedLeafReplayFI` per distinct replay-batch size of ``rows``.

    With ``scratch`` (a shared :class:`~.arena.LeafScratch`) every selector
    borrows the same leaf/merge planes; batches run serially on one stream, so
    the sharing is race-free.
    """
    rows = int(rows)
    batch = min(rows, REPLAY_BATCH)
    sizes = {min(batch, rows - b) for b in range(0, rows, batch)}
    return {size: FusedLeafReplayFI(size, nk, device, module, scratch=scratch) for size in sorted(sizes)}


class Recovery:
    """Mixin providing eager and CUDA-graph conditional exact recovery."""

    def init_recovery_state(self) -> None:
        self.cold_graph = None
        self.dispatch_graph = None
        self.cold_signature = None
        self.cold_args = None
        self.cold_inputs = None
        self.cold_outputs = []
        self.retained_cold_entries = []
        self.recovery_child_builds = 0

    def reset_recovery_graphs(self) -> None:
        """Drop the current body/dispatch pair (caller waits for last use first)."""
        self.dispatch_graph = None
        self.cold_graph = None
        self.cold_outputs = []
        self.cold_inputs = None
        self.retained_cold_entries = []
        self.cold_signature = None

    def recovery_body(self):
        qs, k, scale = self.cold_args
        outputs = []
        self.cold_runs.add_(1)
        for begin in range(0, self.rows, self.replay_batch):
            end = min(self.rows, begin + self.replay_batch)
            n = end - begin
            status = self.error[begin:end]
            rv = self.replay_scores[:n]
            rc = self.replay_counts[:n]
            recovered = self.leaf_selectors[n].replay_and_select(
                self.leaf_producer,
                qs[begin:end],
                k,
                scale,
                self.w[begin:end],
                self.starts[begin:end],
                self.ends[begin:end],
                status,
                rv,
                rc,
                logical_nk=self.recovery_logical_nk,
            )
            self.publisher.recovered(recovered, self.order[begin:end], status, self.output)
            self.replay_work[begin:end].copy_(rc)
            outputs.append(recovered)
        return outputs

    def recover_eager(self) -> bool:
        """Exact eager recovery: one host readback, body only when any row failed."""
        if bool(self.error.any()):
            self.recovery_body()
            return True
        return False

    def attach_conditional(self) -> None:
        """Inside an outer capture: conditionally launch the captured body."""
        self.conditional.attach_if_any(self.error, False, self.cold_graph.raw_cuda_graph())

    def dispatch_recovery(self) -> None:
        """Run recovery for the current call in whichever mode applies."""
        if self.cold_graph is not None and self.call_signature == self.cold_signature:
            if torch.cuda.is_current_stream_capturing():
                self.attach_conditional()
            else:
                self.dispatch_graph.replay()
        else:
            self.recover_eager()

    def prepare_cold_graph(self) -> None:
        # All cold native/FI variants have already executed in the untimed warm call.
        # Captured Q/W/order/status are owned static buffers; K/scale must retain this
        # ordinary cache identity. The graphs and allocated outputs own their lifetime.
        if self.recovery_logical_nk is not None:
            if (
                self.cold_graph is not None
                and self.dispatch_graph is not None
                and self.cold_signature == self.call_signature
            ):
                return
            # Retained parents already lease their old child and all operands.
            # Only one compatible body/dispatch pair is current in this slot.
            self.dispatch_graph = None
            self.cold_graph = None
            self.cold_outputs = []
            self.cold_inputs = None
            self.retained_cold_entries = []
        elif self.cold_graph is not None:
            self.retained_cold_entries.append(
                (self.cold_graph, self.dispatch_graph, self.cold_outputs, self.cold_inputs)
            )
        self.cold_inputs = self.cold_args
        device = self.error.device
        with torch.cuda.device(device):
            stream = new_capture_stream(device)
            stream.wait_stream(torch.cuda.current_stream(device))
            body = new_capture_graph(keep_graph=True)
            with capture_preserving_host_cache(body, stream):
                outputs = self.recovery_body()
            # Keep every recovery operand alive if a parent outlives this slot.
            body._dosa_recovery_inputs = (
                self.cold_inputs,
                outputs,
                self.w,
                self.starts,
                self.ends,
                self.error,
                self.order,
                self.output,
                self.replay_scores,
                self.replay_counts,
                self.replay_work,
                self.cold_runs,
                self.leaf_selectors,
                self.recovery_logical_nk,
            )
            self.cold_graph = body
            self.cold_outputs = outputs
            dispatch_stream = new_capture_stream(device)
            dispatch_stream.wait_stream(torch.cuda.current_stream(device))
            dispatch = new_capture_graph()
            with capture_preserving_host_cache(dispatch, dispatch_stream):
                self.conditional.attach_if_any(self.error, False, body.raw_cuda_graph())
            dispatch._dosa_recovery_lease = (body, outputs, self.cold_inputs)
        self.dispatch_graph = dispatch
        self.cold_signature = self.call_signature
        self.recovery_child_builds += 1
        self.cold_runs.zero_()
