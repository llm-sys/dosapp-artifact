"""Opt-in SGLang prefill hook for DoSA++ (H=32 and H=64). Unsupported workloads keep the official path.

Wiring (from the DSA indexer):

* ``prepare(indexer)`` once per indexer layer during model construction.
* ``try_prefill(...)`` before the official ragged Top-K; ``False`` means "not
  handled, run the official path".
* ``reset_request(rid)`` when a request finishes or is aborted.
* ``flush_caches()`` from the out-of-TTFT ``/flush_cache`` path.

Short-length policy is strict ``v8_fair``: rows before key 12288 use the
native prefix selector, later rows run DoSA++, so every ``nk >= 1`` is
accepted. Logical Top-2048 ids are translated to physical KV slots through
``metadata.get_page_table_1()``.
"""

from __future__ import annotations

import logging
import os
import threading

import torch

__all__ = ["flush_caches", "prepare", "reset_request", "try_prefill"]

logger = logging.getLogger(__name__)

_lock = threading.Lock()
_selectors: dict = {}   # (device_index, heads) -> DoSAPlusSelector
_last_layer: dict = {}  # heads -> highest prepared layer id
_logical: dict = {}     # device_index -> int32 [rows, 2048] staging buffer
_reported: set = set()
_warned: set = set()

MAX_ROWS = 32768
PAGE_BYTES = 8448  # 64 keys x (128 FP8 bytes + 4 scale bytes)


def _env(name: str, default):
    """Read ``name`` from ``sglang.srt.environ.envs`` when registered, else ``os.environ``."""
    try:
        from sglang.srt.environ import envs

        var = getattr(envs, name, None)
        if var is not None:
            return var.get()
    except ImportError:
        pass
    raw = os.environ.get(name)
    if raw is None:
        return default
    if isinstance(default, bool):
        return raw.strip().lower() in ("1", "true", "yes", "on")
    return type(default)(raw)


def _eligible(indexer) -> bool:
    return (
        bool(_env("SGLANG_DOSA_PLUSPLUS", False))
        and torch.cuda.is_available()
        and torch.cuda.get_device_capability() == (10, 0)
        and int(indexer.n_heads) in (32, 64)
        and int(indexer.head_dim) == 128
        and int(indexer.index_topk) == 2048
        and int(indexer.num_init_tokens) == 0
        and int(indexer.num_local_tokens) == 0
        and not getattr(indexer, "dsa_enable_prefill_cp", False)
        and not getattr(indexer, "logits_with_pp_recv", False)
    )


def _make_config(heads: int):
    from .config import DoSAPlusConfig

    persist = _env("SGLANG_DOSA_PLUSPLUS_PERSIST", "")
    return DoSAPlusConfig(
        heads=heads,
        target=int(_env("SGLANG_DOSA_PLUSPLUS_TARGET", 12288)),
        chunk_size=int(_env("SGLANG_DOSA_PLUSPLUS_CHUNK_SIZE", 16384)),
        use_graph=bool(_env("SGLANG_DOSA_PLUSPLUS_GRAPH", True)),
        persist=None if persist in ("", None) else str(persist).strip().lower() in ("1", "true", "yes", "on"),
        max_cached=int(_env("SGLANG_DOSA_PLUSPLUS_MAX_CACHED", 320)),
        last_layer=_last_layer.get(heads),
    )


def _selector(device: torch.device, heads: int):
    key = (device.index, heads)
    sel = _selectors.get(key)
    if sel is None:
        from .selector import DoSAPlusSelector

        sel = DoSAPlusSelector(_make_config(heads), strict_prior=False)
        _selectors[key] = sel
    return sel


def _logical_buffer(device: torch.device, rows: int) -> torch.Tensor:
    buf = _logical.get(device.index)
    if buf is None or buf.shape[0] < rows:
        buf = torch.empty((max(rows, 16384), 2048), device=device, dtype=torch.int32)
        _logical[device.index] = buf
    return buf[:rows]


def prepare(indexer) -> None:
    """Record the layer depth and build/load the head-specific extensions at model load."""
    if not _eligible(indexer):
        return
    heads = int(indexer.n_heads)
    with _lock:
        _last_layer[heads] = max(_last_layer.get(heads, -1), int(indexer.layer_id))
        first = heads not in _warned
        _warned.add(heads)
    from .build import load_modules

    load_modules(heads)
    if first:
        logger.warning("DoSA++ approximate indexer enabled (H=%d); Top-K recall is not guaranteed per query", heads)


def try_prefill(indexer, batch, layer_id, q, weights, metadata, starts, ends, table64, result, pool) -> bool:
    """Run DoSA++ for a single-request prefill chunk; return ``False`` to fall back."""
    if not _eligible(indexer) or torch.cuda.is_current_stream_capturing():
        return False
    if (
        getattr(metadata.topk_transform_method, "name", None) != "PAGED"
        or getattr(metadata, "force_unfused_topk", False)
    ):
        return False
    lengths = metadata.get_indexer_seq_len_cpu()
    rows = int(starts.numel())
    heads = int(indexer.n_heads)
    # ``starts``/``ends`` feed kernels that read ``rows`` elements with no
    # bounds mask: a wrong device, dtype or length silently reads garbage.
    if (
        starts.device != ends.device
        or starts.device.type != "cuda"
        or starts.dtype != torch.int32
        or ends.dtype != torch.int32
        or starts.numel() != rows
        or ends.numel() != rows
    ):
        return False
    if (
        lengths is None
        or lengths.device.type != "cpu"
        or lengths.numel() != 1
        or batch.extend_seq_lens_cpu is None
        or len(batch.extend_seq_lens_cpu) != 1
        or int(batch.extend_seq_lens_cpu[0]) != rows
        or batch.rids is None
        or len(batch.rids) != 1
        or rows <= 0
        or rows > MAX_ROWS
    ):
        return False
    nk = int(lengths[0])
    query_start = nk - rows
    if nk < 1 or query_start < 0:
        return False

    device = q.device
    q_rows = q[:rows]
    w_rows = weights[:rows].reshape(rows, heads)
    if q_rows.dtype != torch.float8_e4m3fn or tuple(q_rows.shape) != (rows, heads, 128):
        return False
    if w_rows.dtype != torch.float32:
        return False
    if not q_rows.is_contiguous():
        q_rows = q_rows.contiguous()
    if not w_rows.is_contiguous():
        w_rows = w_rows.contiguous()

    cache = indexer._get_index_k_read_buffer(pool, layer_id)
    table1 = metadata.get_page_table_1()
    if (
        cache.dtype != torch.uint8
        or not cache.is_contiguous()
        or cache.numel() % PAGE_BYTES
        or table64.dtype != torch.int32
        or table64.ndim != 2
        or len(table64) != 1
        or table64.shape[1] < (nk + 63) // 64
        or table1.dtype != torch.int32
        or table1.ndim != 2
        or len(table1) != 1
        or table1.shape[1] < nk
        or result.ndim != 2
        or result.shape[0] < rows
        or result.shape[1] != 2048
        or any(t.device != device for t in (cache, table64, table1, result))
    ):
        return False
    pages = cache.view(-1, PAGE_BYTES)
    table = table64[0]
    if not table.is_contiguous():
        table = table.contiguous()

    from .arena import get_cached_ends
    from .triton_ops import transform_index_page_table_decode_fast

    # Single request: starts are zero and ends are the causal ramp [query_start + 1, nk].
    ends_rows = get_cached_ends(device, query_start, rows)
    with _lock:
        sel = _selector(device, heads)
        logical = _logical_buffer(device, rows)
        sel.select_paged(
            q_rows, w_rows, ends_rows, layer=int(layer_id), n=nk, query_start=query_start,
            pages=pages, table=table, out=logical, rid=batch.rids[0],
        )
        transform_index_page_table_decode_fast(
            table1.expand(rows, -1), logical, result=result[:rows], page_size=1
        )
        if heads not in _reported:
            _reported.add(heads)
            logger.info("DoSA++ prefill active: H=%d Q=%d K=%d", heads, rows, nk)
    return True


def reset_request(rid) -> None:
    """Forget HOT priors for ``rid`` on every selector (call on request finish/abort)."""
    with _lock:
        for sel in _selectors.values():
            sel.reset(rid)


def flush_caches(*, drop_arena: bool = False) -> None:
    """Out-of-TTFT flush: reset selectors, release cached runners, run deferred cleanup."""
    with _lock:
        if not _selectors:
            return
        from .selector import clear_cache, run_deferred_cleanup

        for sel in _selectors.values():
            sel.reset(None)
        clear_cache(None, drop_arena=drop_arena)
        run_deferred_cleanup()
        if drop_arena:
            _logical.clear()
