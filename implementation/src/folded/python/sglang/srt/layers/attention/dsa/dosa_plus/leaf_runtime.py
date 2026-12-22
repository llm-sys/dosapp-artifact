"""Fused leaf production on top of the proven FI hierarchy (H=32 and H=64).

Adapted from ``refs/dosa_plus/leaf_runtime.py``. ``module`` is the
head-specific ``recovery_h32``/``recovery_h64`` extension; its
``gather``/``final_meta``/``publish`` hierarchy entry points and the
``replay_and_leaf``/``replay_and_leaf_capacity`` producers share one signature
across head counts, so no per-head branching is needed here.
"""

from __future__ import annotations

import torch

from .fi_output import topk_into
from .hierarchy_parent import MAX_FAILED_ROWS, HierarchicalReplayFI

__all__ = ["FusedLeafReplayFI"]


class FusedLeafReplayFI(HierarchicalReplayFI):
    """Replay failed rows, select per-leaf Top-2048, merge and publish.

    Pass ``scratch`` (a :class:`~.arena.LeafScratch`) to borrow the large
    leaf/merge/selection planes from the per-device shared scratch instead of
    allocating them per selector.
    """

    def __init__(self, nq: int, nk: int, device, module, *, scratch=None):
        super().__init__(nq, nk, device, module, allocate_planes=scratch is None)
        if scratch is not None:
            scratch.attach(self)
            return
        m = MAX_FAILED_ROWS
        self.leaf_selected = torch.empty((m * self.chunks, 2048), device=self.device, dtype=torch.int32)
        self.merge_selected = torch.empty((m, 2048), device=self.device, dtype=torch.int32)
        self.full_selected = torch.empty((self.nq, 2048), device=self.device, dtype=torch.int32)

    def attach_scratch(self, scratch) -> None:
        """Re-point the large planes at ``scratch`` (dropping any owned planes)."""
        scratch.attach(self)

    def replay_and_select(
        self,
        replay,
        q,
        k,
        scale,
        weights,
        starts,
        ends,
        error,
        dense,
        counts,
        *,
        logical_nk=None,
    ):
        args = (
            q,
            k,
            scale,
            weights,
            starts,
            ends,
            error,
            dense,
            counts,
            self.leaf,
            self.rows,
            self.state,
            self.finite,
            self.leaf_lengths,
        )
        if logical_nk is None:
            replay.replay_and_leaf(*args)
        else:
            replay.replay_and_leaf_capacity(*args, logical_nk)
        return self.select_prepared(dense, counts)

    def select_prepared(self, dense, counts):
        c = self.core
        leaf_ids = topk_into(
            self.leaf,
            self.leaf_zero,
            self.leaf_lengths,
            self.leaf_selected[: len(self.leaf)],
        )
        c.gather(
            self.leaf,
            leaf_ids,
            self.leaf_lengths,
            self.rows,
            self.state,
            self.finite,
            self.merge,
            self.ids,
        )
        c.final_meta(
            counts,
            self.rows,
            self.state,
            self.finite,
            self.merge_lengths,
            self.fallback_lengths,
            self.chunks,
        )
        selected = topk_into(self.merge, self.merge_zero, self.merge_lengths, self.merge_selected)
        output = topk_into(
            dense,
            self.full_zero,
            self.fallback_lengths,
            self.full_selected[: len(dense)],
        )
        c.publish(self.ids, selected, self.rows, self.state, self.finite, output)
        return output
