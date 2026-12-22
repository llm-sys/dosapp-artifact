"""FI hierarchy state for at most eight finite failed rows, device-only control.

Head-agnostic: the hierarchy consumes per-key FP32 replay scores, so the same
layout serves H=32 and H=64. Adapted from
``refs/dosa_plus/hierarchy_parent.py``; the large leaf/merge/id planes
can instead be borrowed from a shared :class:`~.arena.LeafScratch`.
"""

from __future__ import annotations

import torch

__all__ = ["HierarchicalReplayFI", "LEAF_KEYS", "MAX_FAILED_ROWS"]

MAX_FAILED_ROWS = 8
LEAF_KEYS = 32768
_BORROWED = ("leaf", "merge", "ids", "leaf_selected", "merge_selected", "full_selected")


class HierarchicalReplayFI:
    """Control and length buffers for one replay batch of ``nq`` rows over ``nk`` keys.

    ``allocate_planes=False`` skips the large ``leaf``/``merge``/``ids`` planes;
    the caller must then attach external storage (``LeafScratch.attach``).
    """

    def __init__(self, nq: int, nk: int, device, module, *, allocate_planes: bool = True):
        nq, nk = int(nq), int(nk)
        if not (0 < nq <= 512 and 0 < nk):
            raise ValueError(f"HierarchicalReplayFI requires 0 < nq <= 512 and nk > 0, got {nq=} {nk=}")
        self.core = module
        self.nq = nq
        self.nk = nk
        self.chunks = (nk + LEAF_KEYS - 1) // LEAF_KEYS
        self.device = torch.device(device)
        self.scratch = None

        def i(*shape):
            return torch.empty(shape, device=self.device, dtype=torch.int32)

        m = MAX_FAILED_ROWS
        self.rows = i(m)
        self.state = i(1)
        self.finite = i(m)
        self.leaf_lengths = i(m * self.chunks)
        self.merge_lengths = i(m)
        self.fallback_lengths = i(nq)
        if allocate_planes:
            self.leaf = torch.empty((m * self.chunks, LEAF_KEYS), device=self.device, dtype=torch.float32)
            self.merge = torch.empty((m, self.chunks * 2048), device=self.device, dtype=torch.float32)
            self.ids = i(m, self.chunks * 2048)
        else:
            self.leaf = self.merge = self.ids = None
        self.leaf_zero = torch.zeros_like(self.leaf_lengths)
        self.merge_zero = torch.zeros_like(self.merge_lengths)
        self.full_zero = torch.zeros(nq, device=self.device, dtype=torch.int32)

    def nbytes(self) -> int:
        """Bytes owned by this selector (views borrowed from ``LeafScratch`` excluded)."""
        borrowed = set(_BORROWED) if self.scratch is not None else set()
        return sum(
            x.numel() * x.element_size()
            for name, x in vars(self).items()
            if isinstance(x, torch.Tensor) and name not in borrowed
        )
