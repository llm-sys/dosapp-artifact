"""Unified DoSA++ Q4 2:2 prefill selector for H=32 and H=64 (6K and 12K targets).

Behaviour follows ``refs/v8_fair/unified_{glm,h64}_selector.py``:

* Rows with ``query_start < 12288`` use :func:`fast_native_prefix_select`;
  rows at or above it run the full :class:`~.core.DoSAPlusCore` pipeline. A
  chunk straddling the boundary is split at
  ``short = min(len(q), max(0, 12288 - query_start))``. There is no 192K/64K
  fallback threshold.
* ``persist=True``: one LRU cache of :class:`PreparedSlot` runners (bounded by
  ``max_cached``) sharing a per-``(device, heads)`` :class:`FixedScratchArena`
  and one CUDA graph pool per device.
* ``persist=False``: one ephemeral runner per selector. Dropped runners are
  *retired* (graphs kept alive until their ``last_done`` event completes, polled
  without blocking, at most ``_MAX_RETIRED`` queued at once) and
  ``gc.collect``/``empty_cache`` are deferred to :func:`run_deferred_cleanup`,
  which callers invoke outside TTFT. The zero-sync / zero-GC guarantee covers
  the warmed steady state, i.e. a replay that hits an already-captured graph;
  a cold capture in :mod:`.private_capture` synchronizes once per new geometry,
  matching upstream's per-shape capture cost.
* HOT priors are keyed by ``(rid, layer)`` so interleaved requests never share
  a permutation.

The differences from the reference are structural only: no runtime source
editing, no attribute proxies, and the per-request prior isolation above.
"""

from __future__ import annotations

import gc
import threading
from functools import lru_cache
from collections import OrderedDict

import deep_gemm
import flashinfer
import torch

from .arena import (
    FixedScratchArena,
    LeafScratch,
    clear_graph_pool,
    gather_paged_prefix,
    get_dev_sync,
    shared_graph_pool,
    zero_starts,
)
from .config import INDEX_SEED, DoSAPlusConfig
from .core import TOPK, DoSAPlusCore
from .hot_prior import HISTORY_ROWS, HotPriorBuilder
from .triton_ops import gather_keys

__all__ = [
    "DoSAPlusSelector",
    "PreparedSlot",
    "clear_cache",
    "fast_native_prefix_select",
    "run_deferred_cleanup",
]


# ---------------------------------------------------------------------------
# Native prefix selector
# ---------------------------------------------------------------------------


@lru_cache(None)
def _ragged_selector():
    from .build import _load, source_tree
    return _load("ragged", source_tree() / "dosa_plus_ragged/prefix.cu", (), False)


def fast_native_prefix_select(q, w, k, scales, ends, *, out=None):
    """Ragged exact Top-2048, including shorter rows and deterministic ties."""
    n, rows = len(k), len(q)
    if out is None:
        out = torch.empty((rows, TOPK), device=q.device, dtype=torch.int32)
    elif out.dtype != torch.int32 or not out.is_contiguous() or out.device != q.device:
        return out.copy_(fast_native_prefix_select(q, w, k, scales, ends))
    if out.shape != (rows, TOPK) or ends.numel() != rows:
        raise ValueError("prefix needs one length and 2048 output positions per query")
    if not rows:
        return out
    ends = ends.to(dtype=torch.int32, device=q.device).contiguous()
    starts = zero_starts(rows, q.device)
    if n > TOPK:
        logits = deep_gemm.fp8_fp4_mqa_logits((q, None), (k, scales), w, starts, ends, clean_logits=False)
    if n <= INDEX_SEED:
        with torch.cuda.device(q.device):
            _ragged_selector().run(logits.data_ptr() if n > TOPK else 0, logits.stride(0) if n > TOPK else 0,
                                   ends.data_ptr(), out.data_ptr(), rows, n,
                                   torch.cuda.current_stream().cuda_stream)
        return out
    pitch = logits.stride(0)
    if logits.storage_offset() + rows * pitch <= logits.untyped_storage().nbytes() // 4:
        scores = logits.as_strided((rows, pitch), (pitch, 1))
    else:
        scores = logits.contiguous()
    return out.copy_(flashinfer.top_k_ragged_transform(scores, starts, ends, TOPK, deterministic=True, dsa_graph_safe=True))


# ---------------------------------------------------------------------------
# Process-wide state
# ---------------------------------------------------------------------------

_LOCK = threading.RLock()
_CACHE: OrderedDict = OrderedDict()   # (device, heads, active, n, variant) -> PreparedSlot
_ARENAS: dict = {}                    # (device, heads) -> FixedScratchArena
_LEAF_SCRATCH: dict = {}              # device -> LeafScratch (shared by both heads)
_IDENTITY: dict = {}                  # device -> int64 arange
_RETIRED: list = []                   # (event, graph objects) awaiting completion
_PENDING = {"flag": False}
_PRIOR_BUILDER = HotPriorBuilder(max_cached=8, shards=8, block=512)
_MAX_RETIRED = 4


def _device_index(device) -> int:
    device = torch.device(device)
    return device.index if device.index is not None else torch.cuda.current_device()


def _round(value: int, quantum: int) -> int:
    return ((int(value) + quantum - 1) // quantum) * quantum


def _identity(device, need: int) -> torch.Tensor:
    """View ``[0, need)`` of a per-device int64 ramp (grown geometrically, never shrunk)."""
    idx, need = _device_index(device), int(need)
    buf = _IDENTITY.get(idx)
    if buf is None or buf.numel() < need:
        cap = max(need, 2 * buf.numel() if buf is not None else 0, 1 << 18)
        buf = torch.arange(cap, device=torch.device("cuda", idx), dtype=torch.int64)
        _IDENTITY[idx] = buf
    return buf[:need]


def _leaf_scratch(device, max_keys: int) -> LeafScratch:
    idx = _device_index(device)
    scratch = _LEAF_SCRATCH.get(idx)
    if scratch is None or scratch.max_keys < int(max_keys):
        # Slots built on a smaller scratch keep their own views alive.
        scratch = LeafScratch(torch.device("cuda", idx), int(max_keys))
        _LEAF_SCRATCH[idx] = scratch
    return scratch


def _defer_cleanup() -> None:
    _PENDING["flag"] = True


def _reap_retired(block: bool = False) -> None:
    """Drop retired graphs whose last replay completed (non-blocking unless ``block``)."""
    keep = []
    for event, graphs in _RETIRED:
        if block or event.query():
            if block:
                event.synchronize()
            del graphs
        else:
            keep.append((event, graphs))
    _RETIRED[:] = keep
    while len(_RETIRED) > _MAX_RETIRED:
        event, _graphs = _RETIRED.pop(0)
        event.synchronize()


def _retire(slot) -> None:
    """Release ``slot`` without a host wait; its graphs outlive their last replay."""
    if slot is None:
        return
    with _LOCK:
        _RETIRED.append(slot.detach())
        _reap_retired()
    _defer_cleanup()


def run_deferred_cleanup(device=None) -> bool:
    """Out-of-TTFT cleanup for memory dropped by the ephemeral path.

    Synchronizes and frees retired graphs, then runs ``gc.collect`` and
    ``torch.cuda.empty_cache``. Returns ``False`` when nothing was pending.
    """
    with _LOCK:
        if not _PENDING["flag"] and not _RETIRED:
            return False
        _PENDING["flag"] = False
        _reap_retired(block=True)
        gc.collect()
        if device is not None and not any(k[0] == _device_index(device) for k in _CACHE):
            clear_graph_pool(device)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
    return True


def clear_cache(device=None, *, drop_arena: bool = False) -> None:
    """Release cached persistent runners (and optionally arenas) for ``device`` or all devices.

    Every runner's ``last_done`` event is synchronized before its graphs are
    freed. Not for use inside TTFT.
    """
    with _LOCK:
        idx = None if device is None else _device_index(device)
        for key in [k for k in _CACHE if idx is None or k[0] == idx]:
            _CACHE.pop(key).release()
        if drop_arena:
            for key in [k for k in _ARENAS if idx is None or k[0] == idx]:
                _ARENAS.pop(key)
            for key in [k for k in _LEAF_SCRATCH if idx is None or k == idx]:
                _LEAF_SCRATCH.pop(key)
        _reap_retired(block=True)
        gc.collect()
        clear_graph_pool(device)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            if drop_arena:
                torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# Prepared runner
# ---------------------------------------------------------------------------


class PreparedSlot:
    """One ``(active, n)`` runner: a :class:`DoSAPlusCore` plus its key/output planes.

    ``pk``/``ps``/``permutation``/``logical_output`` are arena views when an
    arena is attached, so a captured ``parent_graph`` keeps valid pointers
    across refreshes. ``refresh_*`` always runs outside the graph.
    """

    def __init__(self, core: DoSAPlusCore, *, arena=None, use_two_stream: bool = False):
        self.core = core
        self.arena = arena
        self.active, self.n, self.rows, self.nk = core.active, core.n, core.rows, core.nk
        self.heads = core.heads
        self.use_two_stream = bool(use_two_stream)
        dev = core.device
        if arena is not None:
            self.pk = arena.view("pk", (self.nk, 128), torch.float8_e4m3fn)
            self.ps = arena.view("ps", (self.nk,), torch.float32)
            self.permutation = arena.view("perm", (self.nk,), torch.int64)
            self.logical_output = arena.view("logical_output", (self.active, TOPK), torch.int32)
        else:
            self.pk = torch.empty((self.nk, 128), device=dev, dtype=torch.float8_e4m3fn)
            self.ps = torch.empty(self.nk, device=dev, dtype=torch.float32)
            self.permutation = torch.empty(self.nk, device=dev, dtype=torch.int64)
            self.logical_output = torch.empty((self.active, TOPK), device=dev, dtype=torch.int32)
        self.parent_graph = None
        with torch.cuda.device(dev):
            self.last_done = torch.cuda.Event()

    # -- operand refresh ----------------------------------------------------

    def _check_query(self, q, w, ends, perm) -> None:
        a, h = self.active, self.heads
        if q.dtype != torch.float8_e4m3fn or tuple(q.shape) != (a, h, 128) or not q.is_contiguous():
            raise ValueError(f"PreparedSlot expects contiguous FP8 q of shape {(a, h, 128)}, got {q.dtype} {tuple(q.shape)}")
        if w.dtype != torch.float32 or tuple(w.shape) != (a, h) or not w.is_contiguous():
            raise ValueError(f"PreparedSlot expects contiguous FP32 w of shape {(a, h)}, got {w.dtype} {tuple(w.shape)}")
        if ends.dtype != torch.int32 or ends.numel() != a or not ends.is_contiguous():
            raise ValueError(f"PreparedSlot expects contiguous int32 ends of length {a}")
        if perm.numel() != self.n:
            raise ValueError(f"PreparedSlot expects a permutation of length {self.n}, got {perm.numel()}")

    def _refresh_query(self, q, w, ends) -> None:
        c = self.core
        c.upstream.refresh_ordered(
            q.view(torch.uint8), w, ends, c.q, c.w, c.starts, c.ends,
            c.order, c.query_tags, c.query_group_counts, c.live_nk, self.n,
        )

    def refresh_paged(self, q, w, ends, perm, pages, table) -> None:
        """Stage Q/W/ends and gather HOT-permuted keys from the 64-key paged cache."""
        self._check_query(q, w, ends, perm)
        c = self.core
        if (table.dtype == torch.int32 and perm.dtype == torch.int64 and
                pages.is_contiguous() and table.is_contiguous() and perm.is_contiguous()):
            c.upstream.refresh_paged(
                q.view(torch.uint8), w, ends, c.q, c.w, c.starts, c.ends,
                c.order, c.query_tags, c.query_group_counts, c.live_nk,
                pages, table, perm, self.pk, self.ps, self.permutation, c.inverse,
            )
        else:
            self._refresh_query(q, w, ends)
            gather_keys(pages, pages, perm, self.pk, self.ps, self.permutation, c.inverse,
                        pages=pages, table=table)

    def refresh_dense(self, q, w, k, scales, ends, perm) -> None:
        """Stage Q/W/ends and gather HOT-permuted keys from dense ``k [n,128]`` / ``scales [n]``."""
        self._check_query(q, w, ends, perm)
        if len(k) < self.n or len(scales) < self.n:
            raise ValueError(f"PreparedSlot.refresh_dense needs >= {self.n} keys, got {len(k)}/{len(scales)}")
        self._refresh_query(q, w, ends)
        gather_keys(k, scales, perm, self.pk, self.ps, self.permutation, self.core.inverse)

    # -- execution ----------------------------------------------------------

    def _forward(self, eager_gate: bool):
        return self.core.run(self.pk, self.ps, self.permutation,
                             eager_gate=eager_gate, use_two_stream=self.use_two_stream)

    def _mark_done(self) -> None:
        if not torch.cuda.is_current_stream_capturing():
            self.last_done.record(torch.cuda.current_stream(self.core.device))

    def run(self, *, eager_gate: bool = True, out=None) -> torch.Tensor:
        """Publish to the current caller's buffer without capturing its address."""
        with torch.cuda.device(self.core.device):
            if self.parent_graph is not None:
                self.parent_graph.replay()
            else:
                self._forward(eager_gate)
            dst = self.logical_output if out is None else out
            self.core.publish(self.permutation, dst)
            self._mark_done()
        return dst

    def capture_graph(self, pool=None) -> None:
        """Capture through conditional recovery. Publication uses the live destination."""
        core = self.core
        dev = core.device
        with torch.cuda.device(dev):
            core.prepare_cold_graph()
            _, _, capture_stream, _, _, _ = get_dev_sync(dev)
            current = torch.cuda.current_stream(dev)
            capture_stream.wait_stream(current)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.stream(capture_stream):
                if pool is None:
                    graph.capture_begin()
                else:
                    graph.capture_begin(pool=pool)
                try:
                    self._forward(eager_gate=False)
                finally:
                    graph.capture_end()
            current.wait_stream(capture_stream)
        old_graph = self.parent_graph
        self.parent_graph = graph
        if old_graph is not None:
            self.last_done.synchronize()
            del old_graph

    # -- lifetime -----------------------------------------------------------

    def detach(self):
        """Drop every reference except the graphs; return ``(last_done, graphs)`` for deferred freeing."""
        core = self.core
        graphs = (self.parent_graph,)
        if core is not None:
            graphs += (core.cold_graph, core.dispatch_graph, core.cold_outputs, core.retained_cold_entries)
            core.release()
        self.parent_graph = None
        self.core = None
        self.pk = self.ps = self.permutation = self.logical_output = None
        self.arena = None
        return self.last_done, graphs

    def release(self) -> None:
        """Wait for the last replay, then free the parent graph and the core's graphs."""
        self.last_done.synchronize()
        _event, graphs = self.detach()
        del graphs


# ---------------------------------------------------------------------------
# Selector
# ---------------------------------------------------------------------------


class DoSAPlusSelector:
    """Unified H=32 / H=64 DoSA++ selector.

    Parameters
    ----------
    config:
        :class:`~.config.DoSAPlusConfig`.
    total_tokens:
        Final request length, when known. ``None`` means unbounded: priors are
        always prepared for ``n + chunk_size`` keys and are dropped through
        :meth:`reset` or the per-selector request LRU.
    rid:
        Default request id for calls that do not pass one.
    modules:
        Mapping from :func:`~.build.load_modules`; loaded lazily when omitted.
    strict_prior:
        Raise when a non-first chunk has no stored prior (``KeyError``) or when
        the stored prior was built for more visible keys than the chunk has
        (``ValueError``). With ``False`` the identity permutation is used and
        ``stats['prior_miss']`` is incremented.
    max_prior_requests:
        Number of request ids whose priors are retained (oldest dropped first).
    """

    def __init__(self, config: DoSAPlusConfig, *, total_tokens: int | None = None, rid=None,
                 modules=None, strict_prior: bool = True, max_prior_requests: int = 8):
        if not isinstance(config, DoSAPlusConfig):
            raise TypeError("DoSAPlusSelector expects a DoSAPlusConfig")
        self.config = config
        self.heads = int(config.heads)
        self.total = None if total_tokens is None else int(total_tokens)
        self.rid = rid
        self.persist = config.persist_effective
        self.use_graph = bool(config.use_graph)
        self.chunk_size = int(config.chunk_size)
        self.last_layer = None if config.last_layer is None else int(config.last_layer)
        self.record_width = config.record_width_effective
        self.strict_prior = bool(strict_prior)
        self.max_prior_requests = max(1, int(max_prior_requests))
        self._modules = modules
        self.variant = (self.heads, int(config.target), int(config.cap), int(config.prng_seed),
                        self.record_width, self.use_graph, bool(config.use_two_stream_small), self.persist)
        self.priors: dict = {}
        self._prior_rids: OrderedDict = OrderedDict()
        self.arena = None
        self.ephemeral = None
        self.stats = dict(prefix=0, hit=0, miss=0, graph=0, eager=0, hot_precomputed=0, prior_miss=0)

    # -- modules / arenas ---------------------------------------------------

    @property
    def modules(self):
        if self._modules is None:
            from .build import load_modules

            self._modules = load_modules(self.heads)
        return self._modules

    def _arena_rows(self, rows: int) -> int:
        base = self.config.max_rows if self.config.max_rows is not None else self.chunk_size
        return max(int(base), int(rows))

    def _arena_keys(self, nk: int) -> int:
        if self.config.max_keys is not None:
            return max(int(self.config.max_keys), int(nk))
        ref = self.total if self.total is not None else int(nk)
        return max(262144 if ref <= 262144 else 1048576, int(nk))

    def _persistent_arena(self, device, rows: int, nk: int) -> FixedScratchArena:
        idx = _device_index(device)
        key = (idx, self.heads)
        want_r = _round(self._arena_rows(rows), 256)
        want_k = _round(self._arena_keys(nk), 1024)
        cur = _ARENAS.get(key)
        if (cur is not None and cur.max_rows >= want_r and cur.max_keys >= want_k
                and cur.record_width == self.record_width and cur.cap == int(self.config.cap)):
            return cur
        if cur is not None:
            # Cold path: every cached runner on this device references the old arena.
            clear_cache(device)
            _ARENAS.pop(key, None)
            gc.collect()
            torch.cuda.empty_cache()
        arena = FixedScratchArena(device, max_rows=want_r, max_keys=want_k, heads=self.heads,
                                  cap=int(self.config.cap), record_width=self.record_width)
        _ARENAS[key] = arena
        return arena

    def _ephemeral_arena(self, device, rows: int, nk: int) -> FixedScratchArena:
        want_r = _round(self._arena_rows(rows), 256)
        want_k = _round(max(int(nk), self.total or 0), 1024)
        cur = self.arena
        if (cur is not None and cur.device.index == _device_index(device)
                and cur.max_rows >= want_r and cur.max_keys >= want_k):
            return cur
        self.arena = None
        self.arena = FixedScratchArena(device, max_rows=want_r, max_keys=want_k, heads=self.heads,
                                       cap=int(self.config.cap), record_width=self.record_width)
        return self.arena

    # -- runner acquisition -------------------------------------------------

    def _acquire(self, device, active: int, n: int, refresh):
        """Return ``(slot, fresh)``; ``refresh(slot)`` has been applied, fresh slots already ran."""
        device = torch.device("cuda", _device_index(device))
        rows = (int(active) + 7) // 8 * 8
        nk = max(16384, (int(n) + 127) // 128 * 128)
        with _LOCK:
            if self.persist:
                arena = self._persistent_arena(device, rows, nk)
                key = (device.index, self.heads, int(active), int(n), self.variant)
                slot = _CACHE.get(key)
                if slot is not None:
                    _CACHE.move_to_end(key)
                    self.stats["hit"] += 1
                    refresh(slot)
                    return slot, False
            else:
                slot = self.ephemeral
                if slot is not None and slot.active == int(active) and slot.n == int(n):
                    self.stats["hit"] += 1
                    refresh(slot)
                    return slot, False
                if _CACHE or _ARENAS:
                    # Cold-path guard: persistent state from another arm is still resident.
                    clear_cache(device, drop_arena=True)
                if slot is not None:
                    self.ephemeral = None
                    _retire(slot)
                arena = self._ephemeral_arena(device, rows, nk)
            self.stats["miss"] += 1
            core = DoSAPlusCore(
                device, heads=self.heads, active=int(active), n=int(n), modules=self.modules,
                target=int(self.config.target), cap=int(self.config.cap),
                prng_seed=int(self.config.prng_seed), arena=arena,
                leaf_scratch=_leaf_scratch(device, arena.max_keys),
            )
            # On merged rows the seed and candidate list own disjoint slices of the pool.
            two_stream = core.merge_q4 or (self.config.use_two_stream_small and int(active) <= 8192)
            slot = PreparedSlot(core, arena=arena, use_two_stream=two_stream)
            refresh(slot)
            slot.run(eager_gate=not self.use_graph)
            if self.use_graph:
                pool = None
                if self.persist:
                    if not any(k[0] == device.index and s.parent_graph is not None for k, s in _CACHE.items()):
                        clear_graph_pool(device)
                    pool = shared_graph_pool(device)
                slot.capture_graph(pool=pool)
            if self.persist:
                _CACHE[key] = slot
                while len(_CACHE) > int(self.config.max_cached):
                    _, evicted = _CACHE.popitem(last=False)
                    evicted.release()
            else:
                self.ephemeral = slot
            return slot, True

    def _execute(self, slot, fresh: bool, out_suffix) -> None:
        if fresh:
            self.stats["eager"] += 1
            out_suffix.copy_(slot.logical_output)
            return
        self.stats["graph" if slot.parent_graph is not None else "eager"] += 1
        if (out_suffix.is_contiguous() and out_suffix.dtype == torch.int32
                and out_suffix.device == slot.core.device and out_suffix.ndim == 2):
            slot.run(out=out_suffix)
        else:
            out_suffix.copy_(slot.run())

    # -- HOT priors ---------------------------------------------------------

    def _store_prior(self, rid, layer: int, prior, visible_bound: int = 0) -> None:
        """Store ``(perm, visible_bound)`` for ``(rid, layer)``.

        ``visible_bound`` is the number of keys the permutation was built
        against (``n_prev + 1`` for a :class:`HotPriorBuilder` prior, ``0`` for
        an identity prior). Every swapped logical id of a builder prior is
        ``< visible_bound``, so the permutation is only a permutation of
        ``[0, n)`` for chunks with ``n >= visible_bound``. Storing the bound
        lets :meth:`_prior_for` reject out-of-range reuse instead of slicing an
        out-of-bounds permutation.
        """
        self.priors[(rid, int(layer))] = (prior, int(visible_bound))
        self._prior_rids[rid] = True
        self._prior_rids.move_to_end(rid)
        while len(self._prior_rids) > self.max_prior_requests:
            old, _ = self._prior_rids.popitem(last=False)
            self._drop_priors(old)

    def _drop_priors(self, rid) -> None:
        for key in [k for k in self.priors if k[0] == rid]:
            del self.priors[key]
        self._prior_rids.pop(rid, None)

    def _prior_for(self, rid, layer: int, device, n: int, chunk_start: int) -> torch.Tensor:
        if chunk_start == 0:
            return _identity(device, n)
        entry = self.priors.get((rid, int(layer)))
        if entry is None:
            if self.strict_prior:
                raise KeyError(f"No HOT prior for request {rid!r} layer {layer} (chunk_start={chunk_start})")
            self.stats["prior_miss"] += 1
            return _identity(device, n)
        prior, visible_bound = entry
        if n < int(visible_bound):
            # A builder prior only swaps logical ids inside [0, visible_bound);
            # reusing it for a shorter chunk would slice a permutation of a
            # different range and silently return an out-of-bounds id.
            if self.strict_prior:
                raise ValueError(
                    f"HOT prior for request {rid!r} layer {layer} was built for {visible_bound} visible keys "
                    f"but the chunk only has n={n}"
                )
            self.stats["prior_miss"] += 1
            return _identity(device, n)
        if prior.numel() == n:
            return prior
        if prior.numel() > n:
            # Every swapped id is < visible_bound <= n, so the prefix is a
            # permutation of [0, n).
            return prior[:n]
        return torch.cat((prior, _identity(device, n)[prior.numel():]))

    def update_prior(self, layer, n, tail_ids=None, *, dev=None, rid=None) -> None:
        """Prepare the next chunk's HOT permutation for ``(rid, layer)``.

        ``tail_ids`` are this chunk's published logical ids; only the last 1536
        rows vote, and shorter tails vote with every row they have.
        """
        rid = self.rid if rid is None else rid
        layer, n = int(layer), int(n)
        if self.total is None or n < self.total:
            nxt = n + self.chunk_size if self.total is None else min(self.total, n + self.chunk_size)
            if n <= INDEX_SEED or tail_ids is None:
                device = dev if dev is not None else tail_ids.device
                self._store_prior(rid, layer, _identity(device, nxt), 0)
            else:
                # A builder prior swaps ids inside [0, n + 1); record that bound
                # so a shorter following chunk falls back instead of slicing.
                self._store_prior(rid, layer, _PRIOR_BUILDER.build(tail_ids[-HISTORY_ROWS:], n + 1, nxt), n + 1)
                self.stats["hot_precomputed"] += 1
        elif self.last_layer is not None and layer == self.last_layer:
            self._drop_priors(rid)

    # -- public selection ---------------------------------------------------

    def _check(self, q, w, out) -> None:
        if q.ndim != 3 or q.shape[1] != self.heads or q.shape[2] != 128:
            raise ValueError(f"Selector(heads={self.heads}) expects q [rows, {self.heads}, 128], got {tuple(q.shape)}")
        if len(w) != len(q) or len(out) != len(q) or out.shape[-1] != TOPK:
            raise ValueError("q, w and out must have the same row count and out must be [rows, 2048]")

    @staticmethod
    def _suffix(t, short: int):
        t = t[short:] if short else t
        return t if t.is_contiguous() else t.contiguous()

    def _finish_layer(self, layer: int, n: int) -> None:
        if self.last_layer is not None and int(layer) == self.last_layer and not self.persist:
            # Drop references only; gc/empty_cache are deferred to run_deferred_cleanup.
            slot, self.ephemeral = self.ephemeral, None
            _retire(slot)
            if self.total is not None and int(n) == self.total:
                self.arena = None

    def _select(self, q, w, ends, *, layer, n, query_start, out, rid, build_prior, chunk_start,
                prefix_keys, refresh):
        self._check(q, w, out)
        rid = self.rid if rid is None else rid
        device = q.device
        n, query_start = int(n), int(query_start)
        c_start = query_start if chunk_start is None else int(chunk_start)
        if ends.dtype != torch.int32:
            ends = ends.to(torch.int32)
        short = min(len(q), max(0, INDEX_SEED - query_start))
        if short == len(q):
            k_hot, s_hot = prefix_keys(query_start + short)
            fast_native_prefix_select(q, w, k_hot, s_hot, ends, out=out)
            self.stats["prefix"] += 1
            if build_prior:
                self.update_prior(layer, n, None, dev=device, rid=rid)
            return out
        perm = self._prior_for(rid, layer, device, n, c_start)
        q_suf, w_suf, e_suf = self._suffix(q, short), self._suffix(w, short), self._suffix(ends, short)
        slot, fresh = self._acquire(device, len(q_suf), n, lambda s: refresh(s, q_suf, w_suf, e_suf, perm))
        self._execute(slot, fresh, out[short:])
        if short:
            fast_native_prefix_select(q[:short], w[:short], slot.pk[:INDEX_SEED], slot.ps[:INDEX_SEED],
                                      ends[:short], out=out[:short])
            slot._mark_done()
            self.stats["prefix"] += 1
        if build_prior:
            self.update_prior(layer, n, out[-HISTORY_ROWS:], dev=device, rid=rid)
        self._finish_layer(layer, n)
        return out

    def select_paged(self, q, w, ends, *, layer, n, query_start, pages, table, out,
                     rid=None, build_prior=True, chunk_start=None):
        """Top-2048 logical ids for ``q`` against the 64-key paged index cache.

        ``pages`` is the uint8 ``[num_pages, 8448]`` cache (FP8 K then FP32
        scales per page) and ``table`` the int32 page ids of this request.
        """
        if pages.dtype != torch.uint8 or pages.ndim != 2 or pages.shape[1] != 8448:
            raise ValueError(f"select_paged expects uint8 pages [num_pages, 8448], got {pages.dtype} {tuple(pages.shape)}")
        if table.ndim != 1 or table.numel() < (int(n) + 63) // 64:
            raise ValueError("select_paged expects a 1-D page table covering n keys")
        return self._select(
            q, w, ends, layer=layer, n=n, query_start=query_start, out=out, rid=rid,
            build_prior=build_prior, chunk_start=chunk_start,
            prefix_keys=lambda count: gather_paged_prefix(pages, table, count),
            refresh=lambda s, qs, ws, es, perm: s.refresh_paged(qs, ws, es, perm, pages, table),
        )

    def select_dense(self, q, w, k, scales, ends, *, layer, n, query_start, out,
                     rid=None, build_prior=True, chunk_start=None):
        """Top-2048 logical ids for ``q`` against dense FP8 ``k [>=n,128]`` / FP32 ``scales [>=n]``."""
        if len(k) < int(n) or len(scales) < int(n):
            raise ValueError(f"select_dense needs at least n={n} keys")
        return self._select(
            q, w, ends, layer=layer, n=n, query_start=query_start, out=out, rid=rid,
            build_prior=build_prior, chunk_start=chunk_start,
            prefix_keys=lambda count: (k[:count], scales[:count]),
            refresh=lambda s, qs, ws, es, perm: s.refresh_dense(qs, ws, k, scales, es, perm),
        )

    # -- lifetime -----------------------------------------------------------

    def reset(self, rid=None) -> None:
        """Drop priors for ``rid`` (all when ``None``) and retire the ephemeral runner."""
        if not self.persist:
            slot, self.ephemeral = self.ephemeral, None
            _retire(slot)
            self.arena = None
        if rid is None:
            self.priors.clear()
            self._prior_rids.clear()
        else:
            self._drop_priors(rid)
