"""Symmetric TP8 query-row sharding for DoSA++ (from ``refs/v8_fair/unified_tp8_ops.py``).

Query rows ``[0, qr0)`` are split evenly over the ranks (``shard = ceil(qr0 / world)``);
each rank runs the selector on its slice and the compact ``[shard, 2048]``
int32 ids are exchanged with one ``all_gather_into_tensor``. Every rank then
updates its HOT prior from the *gathered* output so all ranks hold the same
permutation for the next chunk.
"""

from __future__ import annotations

import torch
import torch.distributed as dist

from .arena import get_cached_ends
from .hot_prior import HISTORY_ROWS

__all__ = ["run_dosa_tp8", "shard_bounds"]

_TP8_BUFS: dict = {}


def shard_bounds(qr0, rank, world):
    """Return ``(shard, lo, hi)`` for ``rank`` of ``world`` over ``qr0`` query rows."""
    shard = (int(qr0) + int(world) - 1) // int(world)
    lo = min(int(rank) * shard, int(qr0))
    hi = min((int(rank) + 1) * shard, int(qr0))
    return shard, lo, hi


def _gather_bufs(device, shard, world, topk=2048):
    key = (device.index, int(shard), int(world), int(topk))
    pair = _TP8_BUFS.get(key)
    if pair is None:
        local = torch.empty((shard, topk), device=device, dtype=torch.int32)
        gathered = torch.empty((shard * world, topk), device=device, dtype=torch.int32)
        pair = (local, gathered)
        _TP8_BUFS[key] = pair
    return pair


def run_dosa_tp8(sel, q_fp8, weights, heads, layer_id, n0, qr0, pages, table, group, out, *, rid=None):
    """DoSA++ with symmetric TP8 query-row sharding and a synchronized HOT prior update.

    ``sel`` is a :class:`~.selector.DoSAPlusSelector`; ``n0`` is the visible key
    count of the chunk's last row and ``qr0`` its row count, so the chunk
    starts at ``n0 - qr0``. ``group`` exposes ``rank_in_group``, ``world_size``
    and ``device_group``. ``out[:qr0]`` receives the gathered logical ids.
    """
    device = q_fp8.device
    rank = group.rank_in_group
    world = group.world_size
    n0, qr0 = int(n0), int(qr0)
    c_start = n0 - qr0
    shard, lo, hi = shard_bounds(qr0, rank, world)
    local, gathered = _gather_bufs(device, shard, world, 2048)
    if hi - lo < shard:
        local[hi - lo:].fill_(-1)
    if hi > lo:
        q_r = q_fp8[lo:hi]
        if not q_r.is_contiguous():
            q_r = q_r.contiguous()
        w_r = weights[lo:hi].reshape(hi - lo, heads)
        if not w_r.is_contiguous():
            w_r = w_r.contiguous()
        ends_r = get_cached_ends(device, c_start + lo, hi - lo)
        sel.select_paged(
            q_r, w_r, ends_r, layer=int(layer_id), n=n0,
            query_start=c_start + lo, chunk_start=c_start,
            pages=pages, table=table, out=local[:hi - lo], rid=rid, build_prior=False,
        )
    dist.all_gather_into_tensor(gathered, local, group=group.device_group)
    out[:qr0].copy_(gathered[:qr0])
    tail_rows = min(qr0, HISTORY_ROWS)
    sel.update_prior(int(layer_id), n0, out[qr0 - tail_rows:qr0], dev=device, rid=rid)
    return out
