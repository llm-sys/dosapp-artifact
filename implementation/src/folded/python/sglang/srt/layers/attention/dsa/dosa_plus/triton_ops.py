"""Consolidated active Triton kernels for the DoSA++ Q4 2:2 prefill pipeline.

Every kernel body below is the compute math of its frozen reference, unchanged:

===========================  =========================================
kernel / entry               reference
===========================  =========================================
global_sample_sm100_v3       refs/v8_fair/agy_sample_v3.py
local_sample_sm100_v3        refs/v8_fair/agy_sample_v3.py
tag_sample_columns           refs/q4_active/coarse_sample_kernels.py
prefix_sample_bins           refs/q4_active/coarse_sample_kernels.py
cache_grouped_samples        refs/q4_active/coarse_sample_kernels.py
pack_keys / gather_keys      refs/combo_hot/combo_materialize.py
copy_query_inputs            refs/combo_hot/combo_query_copy.py
dual_publish                 refs/combo_hot/combo_dual.py
transform_index_page_table_decode_fast
                             refs/dosa_plus/caller.py
===========================  =========================================

Only staging, validation and Python-level wrappers are new; no arithmetic,
masking or store order was altered.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

__all__ = [
    "cache_grouped_samples",
    "copy_query_inputs",
    "dual_publish",
    "gather_keys",
    "global_sample_sm100_v3",
    "local_sample_sm100_v3",
    "prefix_sample_bins",
    "tag_sample_columns",
    "transform_index_page_table_decode_fast",
]


# ---------------------------------------------------------------------------
# FP8 samplers (verbatim, refs/v8_fair/agy_sample_v3.py)
# ---------------------------------------------------------------------------


@triton.jit
def _or_u32(a, b):
    return a | b


@triton.jit
def _max_nan_f32(a, b):
    return tl.maximum(a, b, propagate_nan=tl.PropagateNan.ALL)


@triton.jit
def global_sample_sm100_v3(
    Q, W, K, Scale, Starts, Ends, Live, SampleIds, Scores, Bits,
    NQ: tl.constexpr, CAPACITY: tl.constexpr, H: tl.constexpr,
    STAGES: tl.constexpr, USE_DOT_DIFF: tl.constexpr,
):
    """Row-pair K-sharing global sampler: 1 program processes rows 4*p and 4*p+1, reading K once."""
    pid = tl.program_id(0)
    r0 = pid * 4
    r1 = r0 + 1
    h = tl.arange(0, H)
    d = tl.arange(0, 128)
    s0 = tl.load(Starts + r0); e0 = tl.load(Ends + r0)
    s1 = tl.load(Starts + r1); e1 = tl.load(Ends + r1)
    live = tl.load(Live)
    q0 = tl.load(Q + r0 * (H * 128) + h[None, :] * 128 + d[:, None]).to(tl.float8e4nv, bitcast=True)
    q1 = tl.load(Q + r1 * (H * 128) + h[None, :] * 128 + d[:, None]).to(tl.float8e4nv, bitcast=True)
    w0 = tl.load(W + r0 * H + h)
    w1 = tl.load(W + r1 * H + h)
    one = tl.full((H,), 1, tl.uint32)
    sh = (h & 31).to(tl.uint32)
    lo_mask = tl.where(h < 32, one << sh, 0)
    hi_mask = tl.where(h >= 32, one << sh, 0)

    for tile in tl.range(4, num_stages=STAGES):
        si = tile * 128 + tl.arange(0, 128)
        key = tl.load(SampleIds + si).to(tl.int32)
        inb = (key >= 0) & (key < live) & (key < CAPACITY)
        kt = tl.load(K + key[:, None] * 128 + d[None, :], inb[:, None], 0).to(tl.float8e4nv, bitcast=True)
        ks = tl.load(Scale + key, inb, 0.0)

        for pair_idx in tl.static_range(2):
            rr = r0 if pair_idx == 0 else r1
            st = s0 if pair_idx == 0 else s1
            en = e0 if pair_idx == 0 else e1
            qt = q0 if pair_idx == 0 else q1
            wt = w0 if pair_idx == 0 else w1
            vis = inb & ((key < 12288) | ((key >= st) & (key < en)))
            dot = tl.dot(kt, qt, out_dtype=tl.float32, max_num_imprecise_acc=32) * ks[:, None]
            score = tl.sum(tl.maximum(dot, 0.0) * wt[None, :], 1)
            if USE_DOT_DIFF:
                allfin = tl.sum(dot - dot, 1) == 0.0
            else:
                allfin = tl.reduce(tl.abs(dot), 1, _max_nan_f32) < float("inf")
            good = allfin & (tl.abs(score) < float("inf"))
            pos = dot > 0.0
            b_lo = tl.reduce(tl.where(pos, lo_mask[None, :], 0), 1, _or_u32)
            if H > 32:
                b_hi = tl.reduce(tl.where(pos, hi_mask[None, :], 0), 1, _or_u32)
                bits = (b_hi.to(tl.uint64) << 32) | b_lo.to(tl.uint64)
            else:
                bits = b_lo.to(tl.uint64)
            off = rr * 512 + si
            tl.store(Scores + off, tl.where(vis, tl.where(good, score, float("nan")), -float("inf")))
            tl.store(Bits + off, tl.where(vis & good, bits, 0).to(tl.int64, bitcast=True))


@triton.jit
def local_sample_sm100_v3(
    Q, W, K, KS, Inverse, Ends, Scores, Bits, Words,
    H: tl.constexpr, BN: tl.constexpr, TILES: tl.constexpr, GROUP: tl.constexpr,
    STAGES: tl.constexpr, USE_DOT_DIFF: tl.constexpr,
):
    """Exact score subgraph verbatim; trimmed bits (32-bit OR halves) and finiteness + staged loop."""
    job = tl.program_id(0)
    groups_per_row: tl.constexpr = 2048 // (BN * TILES)
    block = job // (GROUP * groups_per_row)
    pos = job % (GROUP * groups_per_row)
    local = block * GROUP + (pos % GROUP)
    row = (local // 2) * 4 + 2 + (local % 2)
    grp = pos // GROUP

    h = tl.arange(0, H)
    d = tl.arange(0, 128)
    end_u32 = tl.load(Ends + row).to(tl.uint32)
    q = tl.load(Q + row * (H * 128) + d[:, None] + h[None, :] * 128).to(tl.float8e4nv, bitcast=True)
    weight = tl.load(W + row * H + h)
    one = tl.full((H,), 1, tl.uint32)
    sh = (h & 31).to(tl.uint32)
    lo_mask = tl.where(h < 32, one << sh, 0)
    hi_mask = tl.where(h >= 32, one << sh, 0)

    for t in tl.range(TILES, num_stages=STAGES):
        idx = (grp * TILES + t) * BN + tl.arange(0, BN)
        w = tl.load(Words + idx).to(tl.uint32, bitcast=True)
        base = idx.to(tl.uint32) * end_u32
        lo = base >> 11
        span = ((base + end_u32) >> 11) - lo
        high = tl.inline_asm_elementwise(
            "mul.hi.u32 $0, $1, $2;", constraints="=r,r,r", args=(w, span), dtype=tl.uint32, is_pure=True, pack=1
        )
        logical = lo + high
        good = logical < end_u32
        phys = tl.load(Inverse + logical.to(tl.int32), good, 0).to(tl.int32)
        keys = tl.load(K + phys[:, None] * 128 + d[None, :], good[:, None], 0, cache_modifier=".cg").to(
            tl.float8e4nv, bitcast=True
        )
        dot = tl.dot(keys, q, out_dtype=tl.float32, max_num_imprecise_acc=32)
        dot *= tl.load(KS + phys, good, 0.0)[:, None]
        score = tl.sum(tl.maximum(dot, 0.0) * weight[None, :], 1)
        pos_m = dot > 0.0
        b_lo = tl.reduce(tl.where(pos_m, lo_mask[None, :], 0), 1, _or_u32)
        if H > 32:
            b_hi = tl.reduce(tl.where(pos_m, hi_mask[None, :], 0), 1, _or_u32)
            bits = (b_hi.to(tl.uint64) << 32) | b_lo.to(tl.uint64)
        else:
            bits = b_lo.to(tl.uint64)
        if USE_DOT_DIFF:
            allfin = tl.sum(dot - dot, 1) == 0.0
        else:
            allfin = tl.reduce(tl.abs(dot), 1, _max_nan_f32) < float("inf")
        fin = good & allfin & (tl.abs(score) < float("inf"))
        out_off = row * 2048 + idx
        tl.store(Scores + out_off, tl.where(fin, score, float("nan")))
        tl.store(Bits + out_off, bits.to(tl.int64, bitcast=True))


# ---------------------------------------------------------------------------
# Coarse eight-bin sample grouping (verbatim, refs/q4_active/coarse_sample_kernels.py)
# ---------------------------------------------------------------------------


@triton.jit
def tag_sample_columns(LogicalSource, SampleIds, Live, Tags, Histogram,
                       CAPACITY: tl.constexpr = 1048576,
                       DENSE_SOURCE: tl.constexpr = False,
                       BINS: tl.constexpr = 8):
    """Launch128 CTAs with exactly one warp each; every histogram entry is set."""
    tl.static_assert(BINS == 8)
    tl.static_assert(CAPACITY >= 12288 and CAPACITY <= 2147483647)
    warp = tl.program_id(0)
    column = warp * 32 + tl.arange(0, 32)
    physical = tl.load(SampleIds + column).to(tl.int64)
    if DENSE_SOURCE:
        logical = tl.load(LogicalSource + column).to(tl.int64)
    else:
        logical = tl.load(LogicalSource + physical).to(tl.int64)
    nk = tl.minimum(tl.maximum(tl.load(Live), 12288), CAPACITY).to(tl.uint32)
    leading = tl.inline_asm_elementwise(
        "clz.b32 $0, $1;", constraints="=r,r", args=[nk - 1],
        dtype=tl.int32, is_pure=True, pack=1)
    shift = tl.maximum(32 - leading - 3, 0)
    nonnegative = tl.maximum(logical, 0).to(tl.uint64)
    bucket = tl.minimum(nonnegative >> shift.to(tl.uint64), BINS - 1).to(tl.int32)
    # All32 lanes execute this with one source column each. The mask therefore
    # counts precisely the earlier lanes whose coarse labels match this lane.
    within_warp = tl.inline_asm_elementwise(
        "{ .reg .b32 peers, earlier; "
        "match.any.sync.b32 peers, $1, 0xffffffff; "
        "mov.u32 earlier, %lanemask_lt; "
        "and.b32 peers, peers, earlier; "
        "popc.b32 $0, peers; }",
        constraints="=r,r", args=[bucket], dtype=tl.int32,
        is_pure=True, pack=1)
    #3 bin bits plus5 rank bits fit exactly in uint8. Tags is a uint8 buffer.
    tl.store(Tags + column, (bucket << 5) | within_warp)
    counts = tl.histogram(bucket, BINS)
    tl.store(Histogram + tl.arange(0, BINS) * 128 + warp, counts)


@triton.jit
def prefix_sample_bins(Histogram, BINS: tl.constexpr = 8):
    """One CTA replaces all1024 bin-major counts with exclusive offsets."""
    tl.static_assert(BINS == 8)
    i = tl.arange(0, BINS * 128)
    counts = tl.load(Histogram + i)
    offsets = tl.cumsum(counts, 0) - counts
    tl.store(Histogram + i, offsets)


@triton.jit
def cache_grouped_samples(K, KS, LogicalSource, SampleIds, Tags, Histogram,
                          GroupedIds, GroupedLogical, ColumnOrder, ColumnInverse,
                          SampleK, SampleScale,
                          DENSE_SOURCE: tl.constexpr = False):
    """Gather source K/KS once and scatter cache plus lossless column metadata."""
    column = tl.program_id(0) * 128 + tl.arange(0, 128)
    dim = tl.arange(0, 128)
    tag = tl.load(Tags + column).to(tl.int32)
    destination = tl.load(Histogram + (tag >> 5) * 128 + column // 32) + (tag & 31)
    physical = tl.load(SampleIds + column).to(tl.int64)
    if DENSE_SOURCE:
        key = column.to(tl.int64)
        logical = tl.load(LogicalSource + column).to(tl.int64)
    else:
        key = physical
        logical = tl.load(LogicalSource + physical).to(tl.int64)
    bits = tl.load(K + key[:, None] * 128 + dim[None, :])
    tl.store(SampleK + destination[:, None] * 128 + dim[None, :], bits)
    tl.store(SampleScale + destination, tl.load(KS + key))
    tl.store(GroupedIds + destination, physical)
    tl.store(GroupedLogical + destination, logical)
    tl.store(ColumnOrder + destination, column)
    tl.store(ColumnInverse + column, destination)


# ---------------------------------------------------------------------------
# Materialise keys / permutation (verbatim, refs/combo_hot/combo_materialize.py)
# ---------------------------------------------------------------------------


@triton.jit
def pack_keys(K, S, P, T, Perm, Out, OutS, Forward, Inverse,
              LIVE: tl.constexpr, CAP: tl.constexpr,
              PAGE: tl.constexpr, MAP: tl.constexpr, R: tl.constexpr):
    row = tl.program_id(0) * R + tl.arange(0, R)
    d = tl.arange(0, 16)
    live = row < LIVE
    ix = tl.load(Perm + row, live, 0).to(tl.int32)
    ok = live & (ix >= 0) & (ix < LIVE)
    if PAGE:
        pg = tl.load(T + ix // 64, ok, 0).to(tl.int64)
        offset = ix % 64
        val = tl.load(P.to(tl.pointer_type(tl.uint64)) + pg[:, None] * 1056 + offset[:, None] * 16 + d[None, :],
                      ok[:, None], 0)
        scale = tl.load(P.to(tl.pointer_type(tl.float32)) + pg * 2112 + 2048 + offset, ok, 0.)
    else:
        val = tl.load(K.to(tl.pointer_type(tl.uint64)) + ix[:, None] * 16 + d[None, :], ok[:, None], 0)
        scale = tl.load(S + ix, ok, 0.)
    tl.store(Out.to(tl.pointer_type(tl.uint64)) + row[:, None] * 16 + d[None, :], val, row[:, None] < CAP)
    tl.store(OutS + row, scale, row < CAP)
    if MAP:
        tl.store(Forward + row, tl.where(live, ix, row), row < CAP)
        tl.store(Inverse + ix, row, ok)
        tl.store(Inverse + row, row, (row >= LIVE) & (row < CAP))


def gather_keys(k, s, permutation, out, out_s, forward, inverse, *,
                pages=None, table=None, rows: int = 64, warps: int = 4,
                write_map: bool = True) -> None:
    """Write runner-owned keys, scales, physical->logical and logical->physical maps.

    ``pages``/``table`` select the paged 64-key layout (FP8 K at page offset 0,
    FP32 scales at byte 8192 of each 8448-byte page); otherwise ``k``/``s`` are
    the dense [n,128] / [n] operands. Both branches run in one launch that
    writes ``out`` (``pk``), ``out_s`` (``ps``), ``forward`` (permutation) and
    ``inverse``.
    """
    n = int(permutation.numel())
    cap = int(len(out))
    if n <= 0 or cap <= 0:
        raise ValueError(f"gather_keys requires non-empty permutation/out, got n={n} cap={cap}")
    if rows <= 0:
        raise ValueError(f"gather_keys requires rows > 0, got {rows}")
    paged = pages is not None
    pack_keys[(triton.cdiv(cap, rows),)](
        k, s,
        pages if paged else k,
        table if paged else permutation,
        permutation, out, out_s, forward, inverse,
        n, cap, paged, bool(write_map), rows,
        num_warps=warps,
    )


# ---------------------------------------------------------------------------
# Query operand refresh (verbatim, refs/combo_hot/combo_query_copy.py)
# ---------------------------------------------------------------------------


@triton.jit
def _copy_query_inputs(Q, W, E, DQ, DW, DE, DS, Live,
                       ACTIVE: tl.constexpr, ROWS: tl.constexpr, H: tl.constexpr,
                       N: tl.constexpr, R: tl.constexpr):
    row = tl.program_id(0) * R + tl.arange(0, R)
    src = tl.minimum(row, ACTIVE - 1)
    e = tl.load(E + src, row < ROWS, 0)
    tl.store(DE + row, e, row < ROWS)
    tl.store(DS + row, 0, row < ROWS)
    if tl.program_id(0) == 0:
        tl.store(Live, N)
    d = tl.arange(0, H * 16)
    q = tl.load(Q.to(tl.pointer_type(tl.uint64)) + src[:, None] * H * 16 + d[None, :], row[:, None] < ROWS, 0)
    tl.store(DQ.to(tl.pointer_type(tl.uint64)) + row[:, None] * H * 16 + d[None, :], q, row[:, None] < ROWS)
    h = tl.arange(0, H)
    w = tl.load(W + src[:, None] * H + h[None, :], row[:, None] < ROWS, 0.)
    tl.store(DW + row[:, None] * H + h[None, :], w, row[:, None] < ROWS)


def copy_query_inputs(q, w, ends, out_q, out_w, out_ends, out_starts, live_nk, *,
                      active: int, rows: int, heads: int, n: int,
                      block_rows: int = 2, warps: int = 4) -> None:
    """Refresh Q/W/ends into padded buffers and pad trailing rows with row ``active-1``.

    Also sets ``out_starts = 0`` and ``live_nk = n`` so callers never stage a
    host-side scalar.
    """
    active, rows, n = int(active), int(rows), int(n)
    if not 1 <= active <= rows or n <= 0 or heads not in (32, 64):
        raise ValueError(f"copy_query_inputs requires 1 <= active <= rows and live n, got {active=} {rows=} {n=} {heads=}")
    _copy_query_inputs[(triton.cdiv(rows, int(block_rows)),)](
        q, w, ends, out_q, out_w, out_ends, out_starts, live_nk,
        active, rows, int(heads), n, int(block_rows),
        num_warps=warps,
    )


# ---------------------------------------------------------------------------
# Physical + logical publication (verbatim, refs/combo_hot/combo_dual.py)
# ---------------------------------------------------------------------------


@triton.jit
def _logical(physical, permutation, logical, n: tl.constexpr):
    offsets = tl.program_id(0) * 512 + tl.arange(0, 512)
    ids = tl.load(physical + offsets)
    values = tl.load(permutation.to(tl.pointer_type(tl.int32)) + 2 * tl.where(ids < 0, ids + n, ids))
    tl.store(logical + offsets, values)


@triton.jit
def _both(ordered, physical, order, error, permutation, logical, rows,
          cols: tl.constexpr, nperm, real, BS: tl.constexpr):
    q = tl.program_id(0)
    dst = tl.load(order + q).to(tl.int32)
    offset = tl.program_id(1) * BS + tl.arange(0, BS)
    if tl.load(error + q) != 0:
        ids = tl.load(physical + dst * cols + offset)
    else:
        ids = tl.load(ordered + q * cols + offset)
        tl.store(physical + dst * cols + offset, ids)
    if dst < real:
        p = tl.where(ids < 0, ids + nperm, ids)
        values = tl.load(permutation + p).to(tl.int32)
        tl.store(logical + dst * cols + offset, values)


def dual_publish(ordered_output, output, order, error, permutation, logical_output,
                 rows: int, cols: int = 2048, *, real: int | None = None,
                 block: int = 512, warps: int = 4) -> None:
    """Publish the physical and logical Top-2048 views coherently, post recovery.

    Recovered rows are read from ``output`` (the recovery publisher already
    wrote them) instead of ``ordered_output``; every other row copies the
    ordered result into ``output``. Logical ids are always remapped through the
    per-runner ``permutation``, with negative ids mapped from the tail.
    """
    rows = int(rows)
    real = rows if real is None else int(real)
    if rows <= 0 or cols % block:
        raise ValueError(f"dual_publish requires rows > 0 and cols % block == 0, got {rows=} {cols=} {block=}")
    _both[(rows, cols // int(block))](
        ordered_output, output, order, error, permutation, logical_output,
        rows, int(cols), int(permutation.numel()), real, int(block),
        num_warps=warps,
    )


# ---------------------------------------------------------------------------
# SGLang page-table slot translation (verbatim, refs/dosa_plus/caller.py)
# ---------------------------------------------------------------------------


@triton.jit
def _transform_index_page_table_decode_kernel(
    page_table_ptr: torch.Tensor,
    topk_indices_ptr: torch.Tensor,
    result_ptr: torch.Tensor,
    page_size: tl.constexpr,
    page_table_row_stride: tl.constexpr,
):
    TOPK: tl.constexpr = 2048
    req_id = tl.program_id(0)
    page_table_ptr = page_table_ptr + req_id * page_table_row_stride
    topk_indices_ptr = topk_indices_ptr + req_id * TOPK
    result_ptr = result_ptr + req_id * TOPK

    offset = tl.arange(0, TOPK)  # topk should be 2048
    loaded_topk_indices = tl.load(topk_indices_ptr + offset)
    mask = loaded_topk_indices >= 0
    loaded_kv_indices = tl.load(page_table_ptr + loaded_topk_indices, mask=mask)
    tl.store(result_ptr + offset, loaded_kv_indices, mask=mask)
    tl.store(result_ptr + offset, -1, mask=~mask)


def transform_index_page_table_decode_fast(
    page_table: torch.Tensor,
    topk_indices: torch.Tensor,
    result: torch.Tensor | None = None,
    page_size: int = 1,
) -> torch.Tensor:
    """Translate logical Top-2048 ids through ``page_table`` into physical slots.

    ``page_table`` is ``[qo_len, max_seqlen_k]``; ``topk_indices`` is
    ``[qo_len, 2048]``. Negative sentinel ids map to ``-1``.
    """
    assert page_size == 1
    assert page_table.shape[0] == topk_indices.shape[0]
    assert topk_indices.shape[1] == 2048
    qo_len = topk_indices.shape[0]
    if result is None:
        result = torch.empty_like(topk_indices, dtype=torch.int32)
    _transform_index_page_table_decode_kernel[(qo_len,)](
        page_table,
        topk_indices,
        result,
        page_size,
        page_table_row_stride=page_table.stride(0),
    )
    return result
