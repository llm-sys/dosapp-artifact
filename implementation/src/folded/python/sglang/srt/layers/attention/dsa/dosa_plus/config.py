"""Immutable configuration and exact helper functions for DoSA++ Q4 2:2 prefill.

Every helper here reproduces a ``v8_fair`` definition verbatim in behaviour:

* :func:`default_record_width`  - ``unified_glm_selector.py:216`` /
  ``unified_h64_selector.py:242``. One record width per (heads, target, persist)
  so 6K and 12K targets share a single ``FixedScratchArena`` with zero eviction.
* :func:`optimal_scan_parts`    - ``unified_kernels.py:122-136`` (
  scan_v7a_x32 partition schedule). Takes the *real* active row count, never the
  padded one.
* :func:`pool_bounds`           - 128-ID page pool sizing for the exact
  completion page table.
* :func:`sample_ids`            - the deterministic 512/4096-stride sample set.

There is deliberately no 192K/64K fallback threshold and no ``min_seq_len``
knob: rows below ``seed`` run the native prefix selector, rows at or above it run
the full pipeline, and a chunk that straddles the boundary is split at
``min(len(q), max(0, seed - query_start))`` by the caller.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

__all__ = [
    "DoSAPlusConfig",
    "default_record_width",
    "optimal_scan_parts",
    "pool_bounds",
    "sample_ids",
]

# Number of retained HOT pairs whose seed scores are produced by deep_gemm.
INDEX_SEED = 12288


def default_record_width(heads: int, target: int, persist: bool) -> int:
    """Per-row byte width of the exact Record5 score plane.

    ``persist=True`` keeps one width for every target so the LRU arena is never
    resized between 6K and 12K runs. Ephemeral runners may use the narrower 6K
    width because the arena is discarded after the request.
    """
    heads, target, persist = int(heads), int(target), bool(persist)
    if heads == 32:
        if persist:
            return 28672
        return 20480 if target <= 6000 else 28672
    if heads == 64:
        if persist:
            return 49152
        return 40960 if target <= 6000 else 49152
    raise ValueError(f"DoSA++ supports heads=32 or heads=64, got {heads}")


def optimal_scan_parts(n: int, real_rows: int) -> int:
    """Chunk-aware scan_v7a_x32 partition schedule.

    ``real_rows`` is the number of *active* query rows, not the padded
    reservation: padding rows carry ``tau = inf``/zero words and would otherwise
    select the wrong partition count for short tail chunks.
    """
    n, rows = int(n), int(real_rows)
    if rows >= 24576:  # 32K chunk
        return 8 if n >= 524288 else 4
    if rows >= 12288:  # 16K chunk
        if n >= 524288:
            return 12
        return 8 if n >= 262144 else 4
    if rows >= 6144:  # 8K chunk
        return 16 if n >= 524288 else 8
    # <= 4K rows (TP8 query-row shards or short tail)
    if rows <= 2048 and n >= 524288:
        return 32
    return 16 if n >= 262144 else 8


def pool_bounds(rows: int, cap: int = 16384) -> tuple[int, int]:
    """Return ``(pages, tasks)`` for the 128-ID exact completion page pool.

    ``pages`` is the page-table width (one page per 128 candidate IDs) including
    the grouped-sample slack, ``tasks`` is the number of per-row packets.
    """
    rows, cap = int(rows), int(cap)
    if rows <= 0 or cap <= 0 or cap % 128:
        raise ValueError(f"pool_bounds requires rows > 0 and cap % 128 == 0, got rows={rows} cap={cap}")
    pages = (rows * cap + 127 * (rows + rows // 4)) // 128
    tasks = rows * (cap // 128)
    return pages, tasks


def sample_ids(length: int, count: int, device: torch.device | str) -> torch.Tensor:
    """Deterministic stratified sample indices over ``[0, length)``."""
    length, count = int(length), int(count)
    if length <= 0 or count <= 0:
        raise ValueError(f"sample_ids requires length > 0 and count > 0, got length={length} count={count}")
    if count == 1:
        return torch.zeros(1, device=device, dtype=torch.int64)
    return torch.arange(count, device=device, dtype=torch.int64) * (length - 1) // (count - 1)


@dataclass(frozen=True)
class DoSAPlusConfig:
    """Immutable DoSA++ selector configuration.

    ``heads`` selects the compiled exact-completion module (``finish_h32`` /
    ``recovery_h32`` or ``finish_h64`` / ``recovery_h64``); every other field is
    head-independent.
    """

    heads: int
    target: int = 12288
    cap: int = 16384
    seed: int = INDEX_SEED
    prng_seed: int = 2027
    chunk_size: int = 16384
    max_rows: int | None = None
    max_keys: int | None = None
    record_width: int | None = None
    use_graph: bool = True
    persist: bool | None = None
    use_two_stream_small: bool = False
    max_cached: int = 320
    last_layer: int | None = None

    def __post_init__(self) -> None:
        heads, target, cap = int(self.heads), int(self.target), int(self.cap)
        if heads not in (32, 64):
            raise ValueError(f"DoSAPlusConfig.heads must be 32 or 64, got {self.heads}")
        if cap < 2048 or cap % 128:
            raise ValueError(f"DoSAPlusConfig.cap must be a positive multiple of 128 >= 2048, got {cap}")
        if not 2048 <= target <= cap:
            raise ValueError(f"DoSAPlusConfig.target must satisfy 2048 <= target <= cap ({cap}), got {target}")
        if int(self.seed) != INDEX_SEED:
            raise ValueError(
                f"DoSAPlusConfig.seed is fixed at {INDEX_SEED} (HOT prefix compiled into seed5 kernels), got {self.seed}"
            )
        if INDEX_SEED > cap:
            raise ValueError(f"DoSAPlusConfig.cap ({cap}) must be >= seed ({INDEX_SEED})")
        if int(self.chunk_size) <= 0:
            raise ValueError(f"DoSAPlusConfig.chunk_size must be positive, got {self.chunk_size}")
        if self.record_width is not None and int(self.record_width) < 2048:
            raise ValueError(f"DoSAPlusConfig.record_width must be >= 2048, got {self.record_width}")
        for name in ("max_rows", "max_keys"):
            value = getattr(self, name)
            if value is not None and int(value) <= 0:
                raise ValueError(f"DoSAPlusConfig.{name} must be positive, got {value}")
        if int(self.max_cached) <= 0:
            raise ValueError(f"DoSAPlusConfig.max_cached must be positive, got {self.max_cached}")
        if self.last_layer is not None and int(self.last_layer) < 0:
            raise ValueError(f"DoSAPlusConfig.last_layer must be >= 0 or None, got {self.last_layer}")

    @property
    def persist_effective(self) -> bool:
        """``persist`` with the documented default: follow ``use_graph``."""
        return bool(self.use_graph if self.persist is None else self.persist)

    @property
    def record_width_effective(self) -> int:
        if self.record_width is not None:
            return int(self.record_width)
        return default_record_width(self.heads, self.target, self.persist_effective)

    @property
    def max_rows_effective(self) -> int:
        if self.max_rows is not None:
            return int(self.max_rows)
        return 32768 if int(self.heads) == 32 else 16384

    @property
    def max_keys_effective(self) -> int:
        return int(self.max_keys) if self.max_keys is not None else int(self.cap)

    def scan_parts(self, key_count: int, real_rows: int) -> int:
        return optimal_scan_parts(key_count, real_rows)

    def pool(self) -> tuple[int, int]:
        return pool_bounds(self.max_rows_effective, self.cap)
