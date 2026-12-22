"""Fixed-pointer GPU scratch arena, leaf recovery scratch and per-device helpers.

Every buffer here is allocated ONCE at its maximum size before any CUDA graph
is captured, so views carved out for a smaller ``(rows, n)`` runner keep stable
addresses across cache hits. The layout mirrors ``v8_fair`` exactly:

* ``FixedScratchArena`` mirrors ``unified_kernels.py:303-398``. Phase A+B
  buffers (``id_pool``/``keep_words``/``page_table``) are dead before
  ``select_dense5`` starts writing the Phase C buffers (``r4.boundary_ids`` /
  ``r4.temporary`` / ``r4.temporary_ids`` / ``replay_scores``), so both groups
  overlay one 256-byte-aligned ``phase_slab``. Every ``v7_*`` metadata buffer
  lives outside the slab so tile metadata can never be clobbered.
* ``LeafScratch`` mirrors ``_get_leaf_scratch`` from ``unified_h64_selector.py``
  but is sized from ``max_keys`` instead of a hardcoded 256 chunks, and is
  shared by H=32 and H=64 because the recovery leaf hierarchy is head-agnostic.

Device helpers (:func:`shared_graph_pool`, :func:`clear_graph_pool`,
:func:`get_cached_ends`, :func:`gather_paged_prefix`, :func:`get_dev_sync`,
:func:`zero_starts`) reproduce the ``v8_fair`` staging behaviour verbatim.
"""

from __future__ import annotations

import torch

__all__ = [
    "FixedScratchArena",
    "LeafScratch",
    "clear_graph_pool",
    "gather_paged_prefix",
    "get_cached_ends",
    "get_dev_sync",
    "shared_graph_pool",
    "zero_starts",
]

SEED = 12288  # HOT prefix size; matches config.INDEX_SEED.

_GRAPH_POOLS: dict = {}
_ENDS_CACHE: dict = {}
_PREFIX_CACHE: dict = {}
_DEV_SYNC: dict = {}
_ZERO_STARTS: dict = {}


def _device_index(device: torch.device) -> int:
    device = torch.device(device)
    return device.index if device.index is not None else torch.cuda.current_device()


def _align256(n: int) -> int:
    return ((int(n) + 255) // 256) * 256


# ---------------------------------------------------------------------------
# Per-device shared staging --------------------------------------------------
# ---------------------------------------------------------------------------


def get_cached_ends(device, start: int, count: int) -> torch.Tensor:
    """Return the contiguous int32 ramp ``[start+1, start+count+1)``.

    Backed by one preallocated per-device buffer so every call is a pure view
    with no allocation and no host synchronization.
    """
    idx = _device_index(device)
    need = int(start) + int(count)
    buf = _ENDS_CACHE.get(idx)
    if buf is None or buf.numel() < need:
        cap = max(need, 1 << 20)
        buf = torch.arange(1, cap + 1, device=device, dtype=torch.int32)
        _ENDS_CACHE[idx] = buf
    return buf[int(start):need]


def gather_paged_prefix(pages: torch.Tensor, table: torch.Tensor, n: int):
    """Gather FP8 ``K [n,128]`` and FP32 ``scale [n]`` from the paged cache.

    Uses fixed per-device staging buffers; one ``index_select`` moves whole
    64-key pages (8192 K bytes + 256 scale bytes) so the copy is a single
    contiguous device-to-device transfer per page block.
    """
    n = int(n)
    npg = (n + 63) // 64
    dev = pages.device
    idx = _device_index(dev)
    buf = _PREFIX_CACHE.get(idx)
    if buf is None or buf[0].shape[0] < npg:
        mp = max(npg, 192)  # 192 * 64 = 12288 keys, the shortest DoSA++ chunk.
        raw_b = torch.empty((mp, 8448), device=dev, dtype=torch.uint8)
        k_b = torch.empty((mp * 64, 128), device=dev, dtype=torch.float8_e4m3fn)
        s_b = torch.empty((mp * 64,), device=dev, dtype=torch.float32)
        buf = (raw_b, k_b, s_b)
        _PREFIX_CACHE[idx] = buf
    raw_b, k_b, s_b = buf
    pids = table[:npg].to(torch.int64)
    torch.index_select(pages, 0, pids, out=raw_b[:npg])
    k_b[:npg * 64].view(torch.uint8).reshape(npg, 8192).copy_(raw_b[:npg, :8192])
    s_b[:npg * 64].view(torch.uint8).reshape(npg, 256).copy_(raw_b[:npg, 8192:8448])
    return k_b[:n], s_b[:n]


def shared_graph_pool(device) -> int:
    """One process-wide CUDA graph pool per device (shared by every runner)."""
    idx = _device_index(device)
    pool = _GRAPH_POOLS.get(idx)
    if pool is None:
        pool = torch.cuda.graph_pool_handle()
        _GRAPH_POOLS[idx] = pool
    return pool


def clear_graph_pool(device=None) -> None:
    """Forget the cached graph pool for ``device`` (or every device)."""
    if device is None:
        _GRAPH_POOLS.clear()
        return
    _GRAPH_POOLS.pop(_device_index(device), None)


def get_dev_sync(device):
    """Return ``(seed_stream, filter_stream, compact_stream, fork, join_seed, join_filter)``.

    ``filter_stream`` runs at high priority so the H=32 two-stream schedule can
    overlap the sample/focus half with the seed half without starving it.
    """
    idx = _device_index(device)
    res = _DEV_SYNC.get(idx)
    if res is None:
        res = (
            torch.cuda.Stream(device=device, priority=0),
            torch.cuda.Stream(device=device, priority=-1),
            torch.cuda.Stream(device=device),
            torch.cuda.Event(enable_timing=False),
            torch.cuda.Event(enable_timing=False),
            torch.cuda.Event(enable_timing=False),
        )
        _DEV_SYNC[idx] = res
    return res


def zero_starts(count: int, device) -> torch.Tensor:
    """Zeroed int32 ``starts`` vector of ``count`` rows (zero-length prefix of a 16K buffer)."""
    n = int(count)
    buf = _ZERO_STARTS.get(device)
    if buf is None or buf.numel() < n:
        buf = torch.zeros(max(n, 16384), device=device, dtype=torch.int32)
        _ZERO_STARTS[device] = buf
    return buf[:n]


# ---------------------------------------------------------------------------
# Fixed scratch arena --------------------------------------------------------
# ---------------------------------------------------------------------------


class FixedScratchArena:
    """Process-global fixed-pointer GPU scratch shared by cached runners.

    Parameters
    ----------
    device:
        Target device for every slot.
    max_rows, max_keys:
        Reservation, rounded up to 256 rows / 1024 keys exactly like the
        reference so the arena identity is stable across 6K and 12K targets.
    heads:
        ``32`` or ``64``; determines the Q/W slot widths.
    cap, record_width:
        Exact-completion capacity and per-row Record5 byte width.
    """

    #: Phase A+B buffers: produced by seed/scan/compact, dead before Phase C.
    PHASE_AB_SLOTS = ("id_pool", "keep_words", "page_table")
    #: Phase C buffers: written by select_dense5/complete_fused/leaf recovery.
    PHASE_C_SLOTS = ("r4.boundary_ids", "r4.temporary", "r4.temporary_ids", "replay_scores")

    def __init__(self, device, *, max_rows: int, max_keys: int, heads: int,
                 cap: int = 16384, record_width: int = 20480):
        self.device = torch.device(device)
        self.max_rows = ((int(max_rows) + 255) // 256) * 256
        self.max_keys = ((int(max_keys) + 1023) // 1024) * 1024
        self.heads = int(heads)
        self.cap = int(cap)
        self.record_width = int(record_width)
        if self.max_rows <= 0 or self.max_keys < SEED:
            raise ValueError(
                f"FixedScratchArena needs max_rows > 0 and max_keys >= {SEED}, "
                f"got {max_rows=} {max_keys=}"
            )
        if self.heads not in (32, 64):
            raise ValueError(f"FixedScratchArena.heads must be 32 or 64, got {heads}")
        if self.cap < 2048 or self.cap % 128:
            raise ValueError(f"FixedScratchArena.cap must be a multiple of 128 >= 2048, got {cap}")
        self.slots: dict = {}
        self._layout: dict = {}
        self.total_bytes = 0
        self._preallocate()

    # -- allocation helpers -------------------------------------------------

    def _alloc_slot(self, name: str, nbytes: int, zero: bool = False) -> torch.Tensor:
        buf = (torch.zeros if zero else torch.empty)(nbytes, dtype=torch.uint8, device=self.device)
        self.slots[name] = buf
        self._layout[name] = (None, 0, nbytes)
        self.total_bytes += nbytes
        return buf

    @staticmethod
    def _align256(n: int) -> int:
        return _align256(n)

    def _pack_overlay(self, slab: torch.Tensor, group: str, items) -> None:
        off = 0
        for name, nb in items:
            self.slots[name] = slab[off:off + nb]
            self._layout[name] = (group, off, nb)
            off += self._align256(nb)

    def _preallocate(self) -> None:
        q, k, h, w = self.max_rows, self.max_keys, self.heads, self.record_width
        pages = (q * self.cap + 127 * (q + q // 4)) // 128
        tasks = q * (self.cap // 128)
        max_tiles = (k + 127) // 128
        max_words = (k - SEED + 31) // 32

        # The largest short window needs one bitmap bit per suffix key
        # and two ID bytes per accepted record. Long-window reservations
        # already contain room for both in the bitmap slot.
        short_suffix = min(k, 65536) - SEED
        short_ids = 2 * min(w, 2048 + short_suffix)
        self.ids_in_bitmap = max_words * 4 >= short_suffix // 8 + short_ids
        record_bytes = w if self.ids_in_bitmap else max(w, short_ids)

        dedicated = [
            ("pk", k * 128),                       # FP8 K bytes
            ("ps", k * 4),                         # FP32 scales
            ("perm", k * 8),                       # int64 permutation
            ("q", q * h * 128),                    # FP8 Q bytes
            ("w", q * h * 4),                      # FP32 weights
            ("solo_tasks", tasks * 2 * 4),         # int32 [tasks, 2]
            ("common_tasks", tasks * 2 * 4),
            ("values", q * record_bytes),
            ("ids", q * w * 4),                    # int32 Record5 ids
            ("output", q * 2048 * 4),
            ("ordered_output", q * 2048 * 4),
            ("logical_output", q * 2048 * 4),
            ("samples", q * 4096 * 4),
            # Dedicated v7 tile-metadata slots: never inside phase_slab.
            ("v7_phys32", max_tiles * 128 * 4),
            ("v7_kmeta", max_tiles * 4 * 4 * 4),
            ("v7_spec_list", (max_words + 4) * 4),
            ("v7_spec_cnt", 256),
            ("v7_first_elig", 256),
        ]
        for name, nb in dedicated:
            self._alloc_slot(name, nb, zero=False)

        phase_ab = [
            ("id_pool", pages * 128 * 4),
            ("keep_words", (q // 4) * max_words * 4 * 4),
            ("page_table", (q + q // 4) * max_tiles * 4),
        ]
        phase_c = [
            ("r4.boundary_ids", q * 4096 * 4),
            ("r4.temporary", q * 8192 * 4),
            ("r4.temporary_ids", q * 8192 * 4),
            ("replay_scores", min(q, 512) * k * 4),
        ]
        ab_sz = sum(self._align256(nb) for _, nb in phase_ab)
        c_sz = sum(self._align256(nb) for _, nb in phase_c)
        slab = self._alloc_slot("phase_slab", max(ab_sz, c_sz), zero=False)
        self._layout["phase_slab"] = (None, 0, max(ab_sz, c_sz))
        self._pack_overlay(slab, "phase_ab", phase_ab)
        self._pack_overlay(slab, "phase_c", phase_c)

        self._alloc_slot("zero.scores", q * 2048 * 4, zero=True)
        self._alloc_slot("zero.bits", q * 2048 * 8, zero=True)
        self._alloc_slot("dummy_f32", 256, zero=True)

    # -- accessors ----------------------------------------------------------

    def view(self, name: str, shape, dtype) -> torch.Tensor:
        """Carve a typed view out of a slot, rejecting overflow."""
        numel = 1
        for d in shape:
            numel *= int(d)
        nbytes = numel * torch.empty((), dtype=dtype).element_size()
        buf = self.slots[name]
        if nbytes > buf.numel():
            raise RuntimeError(f"Arena slot {name} overflow: need {nbytes} > {buf.numel()}")
        return buf[:nbytes].view(dtype).view(tuple(shape))

    def nbytes(self, name: str) -> int:
        return self.slots[name].numel()

    def zero_rows_intact(self) -> bool:
        """True iff the shared zero score/bits planes are still all zeros.

        Both planes are written by short, padded or recovered rows only in lanes
        that never alias a live row; a False result means a kernel scribbled on
        a slot it does not own (LISA-class bug guard).
        """
        for name, stride in (("zero.scores", 2048 * 4), ("zero.bits", 2048 * 8)):
            rows = self.slots[name].view(-1, stride)
            if bool(rows[0::4].any()) or bool(rows[1::4].any()):
                return False
        return True

    def slot_layout_info(self) -> dict:
        """``name -> (slab_group, offset, size)`` for static non-overlap tests.

        ``slab_group`` is ``"phase_ab"``, ``"phase_c"`` or ``None`` for a
        dedicated allocation. Two slots with different non-``None`` groups are
        allowed to share bytes because they are live in disjoint phases; a
        dedicated slot must never alias anything.
        """
        return dict(self._layout)

    def slab_bytes(self, group: str) -> int:
        return max(
            (off + size for g, off, size in self._layout.values() if g == group),
            default=0,
        )


# ---------------------------------------------------------------------------
# Leaf recovery scratch ------------------------------------------------------
# ---------------------------------------------------------------------------


class LeafScratch:
    """Per-device recovery scratch shared by every leaf selector and both heads.

    Sized from ``max_keys`` so a 1M+ context never overflows the historical
    hardcoded 256-chunk (8 batches x 32 chunks) reservation.
    """

    def __init__(self, device, max_keys: int):
        self.device = torch.device(device)
        self.max_keys = int(max_keys)
        self.max_chunks = max(32, (self.max_keys + 32767) // 32768)
        nl, nm = 8 * self.max_chunks, 8 * self.max_chunks * 2048
        self.leaf = torch.empty((nl, 32768), device=self.device, dtype=torch.float32)
        self.merge = torch.empty(nm, device=self.device, dtype=torch.float32)
        self.ids = torch.empty(nm, device=self.device, dtype=torch.int32)
        self.leaf_selected = torch.empty((nl, 2048), device=self.device, dtype=torch.int32)
        self.merge_selected = torch.empty((8, 2048), device=self.device, dtype=torch.int32)
        self.full_selected = torch.empty((512, 2048), device=self.device, dtype=torch.int32)

    def chunks_for(self, nk: int) -> int:
        return (int(nk) + 32767) // 32768

    def attach(self, selector) -> None:
        """Point ``selector``'s recovery buffers at this shared scratch."""
        chunks = int(selector.chunks)
        if chunks > self.max_chunks:
            raise RuntimeError(
                f"LeafScratch covers {self.max_chunks} chunks, selector needs {chunks}"
            )
        nl, nm = 8 * chunks, 8 * chunks * 2048
        selector.leaf = self.leaf[:nl]
        selector.merge = self.merge[:nm].view(8, chunks * 2048)
        selector.ids = self.ids[:nm].view(8, chunks * 2048)
        selector.leaf_selected = self.leaf_selected[:nl]
        selector.merge_selected = self.merge_selected
        selector.full_selected = self.full_selected[:selector.nq]
        selector.scratch = self

    def nbytes(self) -> int:
        return sum(
            t.numel() * t.element_size()
            for t in (self.leaf, self.merge, self.ids, self.leaf_selected,
                      self.merge_selected, self.full_selected)
        )
