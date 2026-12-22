"""GPU HOT prior: canonical pair-swap permutation from a bounded integer ballot.

The previous chunk's last ``<= 1536`` published Top-2048 rows vote for logical
key ids. The ``12288`` most-voted visible ids (ties to the smaller id) become
the HOT prefix; every HOT id outside ``[0, 12288)`` is pair-swapped with a
non-HOT hole inside it, in ascending order on both sides. The result is the
exact permutation the next chunk's ``gather_keys`` applies.

Kernel math is verbatim from ``refs/combo_hot/history_kernel.py``,
``chart_hot/block_hot.py`` (``accumulate``/``combine``),
``chart_hot/radix_i32.py`` (``count_matches``/``prefix``) and
``chart_hot/pointer.py``. The dead ``RadixHOT`` workspace and the
``mark_members``/``swap_pairs`` path that ``VoteGraph.compute`` never runs are
not allocated.

Descriptor layout of the int64 ``ptr[15]`` tensor read by the kernels:

* ``ptr[0]``  - device address of the staged int32 ids ``[rows, 2048]``
* ``ptr[1]``  - ``rows`` (``1536`` for a full history, fewer for a short tail)
* ``ptr[8]``  - device address of the int32 vote vector ``v``
* ``ptr[14]`` - ``visible + 3``
"""

from __future__ import annotations

import threading
from collections import OrderedDict

import torch
import triton
import triton.language as tl

__all__ = ["HISTORY_ROWS", "HotPriorBuilder", "VoteGraph"]

HISTORY_ROWS = 1536
HOT = 12288


# ---------------------------------------------------------------------------
# Kernels (verbatim compute math)
# ---------------------------------------------------------------------------


@triton.jit
def pointer(table, index: tl.constexpr, dtype: tl.constexpr):
    return tl.load(table + index).to(tl.pointer_type(dtype))


@triton.jit
def accumulate(P, Slots, N: tl.constexpr, S: tl.constexpr, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    ids = pointer(P, 0, tl.int32)
    live = tl.load(P + 14) - 3
    rows = tl.load(P + 1)
    v = tl.load(ids + i, i < rows * 2048, -1)
    shard = (tl.program_id(0) // (2048 // B)) % S
    tl.atomic_add(Slots + shard * N + v, 1, (v >= 0) & (v < live), sem='relaxed')


@triton.jit
def combine(Slots, V, N: tl.constexpr, S: tl.constexpr, B: tl.constexpr):
    x = tl.program_id(0) * B + tl.arange(0, B)
    stripes = tl.arange(0, S)
    votes = tl.load(Slots + stripes[:, None] * N + x[None, :], x[None, :] < N, 0)
    tl.store(V + x, tl.sum(votes, axis=0), x < N)


@triton.jit
def histogram(P, Hist, N: tl.constexpr, B: tl.constexpr):
    i = tl.program_id(0)
    x = i * B + tl.arange(0, B)
    v = tl.load(pointer(P, 8, tl.int32) + x, (x < N) & (x < tl.load(P + 14) - 3), 0)
    # Reserve bin zero for real zero votes and padding; positive counts occupy 1..256.
    bins = tl.minimum(v, 256)
    tl.store(Hist + i * 512 + tl.arange(0, 512), tl.histogram(bins, 512))


@triton.jit
def sum_bins(Hist, Sum, T: tl.constexpr, S: tl.constexpr):
    b = tl.program_id(0)
    t = tl.arange(0, S)
    tl.store(Sum + b, tl.sum(tl.load(Hist + t * 512 + b + 1, t < T, 0), 0))


@triton.jit
def cutoff(Sum, Exact, Quota):
    i = tl.arange(0, 256)
    n = tl.load(Sum + i)
    nz = tl.sum(n, 0)
    above = nz - tl.cumsum(n, 0)
    at = (above < 12288) & (above + n >= 12288)
    tl.store(Exact, tl.sum(tl.where(at, i + 1, 0), 0))
    tl.store(Quota, 12288 - tl.where(nz < 12288, nz, tl.sum(tl.where(at, above, 0), 0)))


@triton.jit
def count_matches(P, Exact, Counts, N: tl.constexpr, B: tl.constexpr):
    tile = tl.program_id(0)
    x = tile * B + tl.arange(0, B)
    end = tl.load(P + 14) - 3
    valid = (x < N) & (x < end)
    v = tl.load(pointer(P, 8, tl.int32) + x, valid, -1).to(tl.int32)
    threshold = tl.load(Exact)
    tl.store(Counts + 2 * tile, tl.sum((v > threshold).to(tl.int32), 0))
    tl.store(Counts + 2 * tile + 1, tl.sum((v == threshold).to(tl.int32), 0))


@triton.jit
def prefix(Counts, Target, Offsets, T: tl.constexpr, BT: tl.constexpr):
    i = tl.arange(0, BT)
    greater = tl.load(Counts + 2 * i, i < T, 0)
    same = tl.load(Counts + 2 * i + 1, i < T, 0)
    prev_g = tl.cumsum(greater, 0) - greater
    prev_e = tl.cumsum(same, 0) - same
    quota = tl.load(Target)
    tl.store(Offsets + 2 * i, prev_g + tl.minimum(prev_e, quota), i < T)
    tl.store(Offsets + 2 * i + 1, tl.maximum(0, quota - prev_e), i < T)


@triton.jit
def pair_lists(P, Exact, Offsets, Holes, Outside, Perm, N: tl.constexpr, B: tl.constexpr):
    tile = tl.program_id(0)
    x = tile * B + tl.arange(0, B)
    live = x < tl.load(P + 14) - 3
    v = tl.load(pointer(P, 8, tl.int32) + x, (x < N) & live, -1)
    cutoff = tl.load(Exact)
    eq = (v == cutoff).to(tl.int32)
    keep = (v > cutoff) | ((eq != 0) & (tl.cumsum(eq, 0) <= tl.load(Offsets + 2 * tile + 1)))
    count = tl.load(Offsets + 2 * tile) + tl.cumsum(keep.to(tl.int32), 0)
    inside = tl.load(Offsets + 2 * (12288 // B))
    hole = (x < 12288) & ~keep
    tl.store(Holes + x - count, x, hole)
    tl.store(Outside + count - 1 - inside, x, (x >= 12288) & keep)
    tl.store(Perm + x, x, x < N)


@triton.jit
def apply_pairs(Offsets, Holes, Outside, Perm, B: tl.constexpr):
    j = tl.program_id(0) * 256 + tl.arange(0, 256)
    match = j < 12288 - tl.load(Offsets + 2 * (12288 // B))
    a = tl.load(Holes + j, match, 0)
    b = tl.load(Outside + j, match, 0)
    tl.store(Perm + a, b, match)
    tl.store(Perm + b, a, match)


# ---------------------------------------------------------------------------
# Captured vote workspace
# ---------------------------------------------------------------------------

_CAPTURE = threading.Lock()


class VoteGraph:
    """One fixed-capacity vote workspace replayed through a captured CUDA graph.

    Every tensor lives on ``device``. Inputs are staged into the owned
    ``_ids_buf`` so the captured descriptor never changes address; only
    ``ptr[1]`` (rows) and ``ptr[14]`` (visible + 3) are refreshed per call with
    device-side fills (no pinned upload, no host wait).
    """

    width = 512

    def __init__(self, cap: int, device, shards: int = 8, block: int = 512):
        cap, shards, block = int(cap), int(shards), int(block)
        if cap < HOT or cap & (cap - 1):
            raise ValueError(f"VoteGraph cap must be a power of two >= {HOT}, got {cap}")
        if shards < 1 or shards & (shards - 1):
            raise ValueError(f"VoteGraph shards must be a power of two, got {shards}")
        if block <= 0 or 2048 % block:
            raise ValueError(f"VoteGraph block must divide 2048, got {block}")
        if HOT % self.width:
            raise ValueError("VoteGraph width must divide the HOT prefix")
        self.device = torch.device(device)
        if self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        self.n, self.shards, self.block = cap, shards, block
        dev = self.device
        i32 = dict(device=dev, dtype=torch.int32)
        self.part = torch.empty((shards, cap), **i32)
        self.v = self.part[0] if shards == 1 else torch.empty(cap, **i32)
        self.member = torch.empty(HOT, **i32)       # sorted holes inside [0, HOT)
        self.prefix = torch.empty_like(self.member)  # sorted HOT ids outside [0, HOT)
        self.perm = torch.empty(cap, device=dev, dtype=torch.int64)
        tiles = triton.cdiv(cap, self.width)
        self.hist = torch.empty((tiles, 512), **i32)
        self.totals = torch.empty(256, **i32)
        self.counts = torch.empty((tiles, 2), **i32)
        self.offsets = torch.empty_like(self.counts)
        self.exact, self.quota = torch.empty(2, **i32).split(1)
        self._ids_buf = torch.empty((HISTORY_ROWS, 2048), **i32)
        descriptor = [0] * 15
        descriptor[0] = self._ids_buf.data_ptr()
        descriptor[1] = HISTORY_ROWS
        descriptor[8] = self.v.data_ptr()
        descriptor[14] = HOT + 3
        self.ptr = torch.tensor(descriptor, dtype=torch.int64).to(dev)
        with torch.cuda.device(dev):
            self.last_use = torch.cuda.Event()
        self.g = None

    def compute(self) -> None:
        n, b = self.n, self.width
        t = triton.cdiv(n, b)
        s = triton.next_power_of_2(t)
        self.part.zero_()
        accumulate[(triton.cdiv(HISTORY_ROWS * 2048, self.block),)](self.ptr, self.part, n, self.shards, self.block)
        if self.shards > 1:
            combine[(triton.cdiv(n, 512),)](self.part, self.v, n, self.shards, 512)
        histogram[(t,)](self.ptr, self.hist, n, b)
        sum_bins[(256,)](self.hist, self.totals, t, s)
        cutoff[(1,)](self.totals, self.exact, self.quota)
        count_matches[(t,)](self.ptr, self.exact, self.counts, n, b)
        prefix[(1,)](self.counts, self.quota, self.offsets, t, s)
        pair_lists[(t,)](self.ptr, self.exact, self.offsets, self.member, self.prefix, self.perm, n, b)
        apply_pairs[(HOT // 256,)](self.offsets, self.member, self.prefix, self.perm, b)

    def stage(self, ids: torch.Tensor, visible: int) -> None:
        """Copy ``ids`` into the owned buffer and refresh the dynamic descriptor slots."""
        rows = int(ids.shape[0])
        if ids.dtype != torch.int32 or ids.ndim != 2 or ids.shape[1] != 2048:
            raise ValueError("VoteGraph.stage expects int32 ids of shape [rows, 2048]")
        if not 0 < rows <= HISTORY_ROWS:
            raise ValueError(f"VoteGraph.stage expects 0 < rows <= {HISTORY_ROWS}, got {rows}")
        if ids.device != self.device:
            raise ValueError(f"VoteGraph on {self.device} received ids on {ids.device}")
        self._ids_buf[:rows].copy_(ids)
        self.ptr[1:2].fill_(rows)
        self.ptr[14:15].fill_(int(visible) + 3)

    def capture(self) -> None:
        """Warm up (compiles every Triton kernel) and capture ``compute`` once."""
        if self.g is not None:
            return
        with _CAPTURE:
            if self.g is not None:
                return
            stream = torch.cuda.current_stream(self.device)
            self.compute()
            stream.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, capture_error_mode="thread_local"):
                self.compute()
            self.g = graph

    def run(self, ids: torch.Tensor, visible: int, keys: int) -> torch.Tensor:
        """Return an owned int64 permutation of length ``keys``."""
        visible, keys = int(visible), int(keys)
        if not HOT <= visible <= keys <= self.n:
            raise ValueError(f"VoteGraph.run requires {HOT} <= visible <= keys <= {self.n}, got {visible=} {keys=}")
        with torch.cuda.device(self.device):
            self.stage(ids, visible)
            self.capture()
            self.g.replay()
            stream = torch.cuda.current_stream(self.device)
            ids.record_stream(stream)
            result = self.perm[:keys].clone()
            self.last_use.record(stream)
        return result


# ---------------------------------------------------------------------------
# Bucketed, LRU-bounded builder
# ---------------------------------------------------------------------------


class HotPriorBuilder:
    """Reuse one captured :class:`VoteGraph` per ``(device, stream, capacity)`` bucket.

    The builder owns scratch only; each caller owns the returned permutation.
    Evicted buckets are retired only after their ``last_use`` event completes,
    so an in-flight replay can never observe freed workspace.
    """

    def __init__(self, max_cached: int = 8, *, shards: int = 8, block: int = 512):
        if int(max_cached) < 1:
            raise ValueError("max_cached must be positive")
        self.max_cached = int(max_cached)
        self.shards, self.block = int(shards), int(block)
        self._cache: OrderedDict = OrderedDict()
        self._lock = threading.Lock()

    @staticmethod
    def _prepare_ids(ids: torch.Tensor) -> torch.Tensor:
        if ids.ndim != 2 or ids.shape[1] != 2048 or not ids.is_cuda:
            raise ValueError("HotPriorBuilder expects a CUDA Top-2048 id matrix [rows, 2048]")
        if ids.dtype not in (torch.int32, torch.int64):
            raise ValueError(f"HotPriorBuilder expects int32/int64 ids, got {ids.dtype}")
        ids = ids[-HISTORY_ROWS:]
        if ids.dtype == torch.int64:
            ids = ids.clamp(min=-1, max=2 ** 31 - 1).to(torch.int32)
        return ids.contiguous()

    def _graph(self, device: torch.device, keys: int) -> VoteGraph:
        cap = max(16384, triton.next_power_of_2(int(keys)))
        stream = torch.cuda.current_stream(device).cuda_stream
        key = (device.index, stream, cap)
        with self._lock:
            graph = self._cache.get(key)
            if graph is not None:
                self._cache.move_to_end(key)
                return graph
            while len(self._cache) >= self.max_cached:
                _, retired = self._cache.popitem(last=False)
                retired.last_use.synchronize()
                retired.g = None
            graph = VoteGraph(cap, device, self.shards, self.block)
            self._cache[key] = graph
            return graph

    def build(self, ids: torch.Tensor, visible: int, keys: int) -> torch.Tensor:
        """Return the HOT pair-swap permutation for the next chunk.

        ``ids`` are the previous chunk's published logical ids (only the last
        1536 rows vote), ``visible`` is the causal key count those rows could
        see and ``keys`` is the length of the permutation to return.
        """
        visible, keys = int(visible), int(keys)
        if not HOT <= visible <= keys <= (1 << 30):
            raise ValueError(f"HotPriorBuilder requires {HOT} <= visible <= keys, got {visible=} {keys=}")
        ids = self._prepare_ids(ids)
        if not len(ids):
            raise ValueError("HotPriorBuilder requires at least one published row")
        device = ids.device
        with torch.cuda.device(device):
            return self._graph(device, keys).run(ids, visible, keys)

    __call__ = build

    def clear(self) -> None:
        """Synchronize and drop every cached bucket."""
        with self._lock:
            for graph in self._cache.values():
                graph.last_use.synchronize()
                graph.g = None
            self._cache.clear()

    def __len__(self) -> int:
        return len(self._cache)
