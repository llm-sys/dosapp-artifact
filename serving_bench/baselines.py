"""Optional Figure 4 baseline adapters for logical top-k IDs."""

from functools import lru_cache
import sys

from serving_bench.fetch_hisa import DEFAULT


@lru_cache
def lisa():
    from kernel_bench.lisa import ThresholdSelector

    return ThresholdSelector(max_keys=1 << 20)


def hisa(q, w, ends, gather, out):
    """Run the author's block-8 hierarchy with logical-coordinate top-k."""
    import torch
    if (DEFAULT / "hisa_author").is_dir() and str(DEFAULT) not in sys.path:
        sys.path.insert(0, str(DEFAULT))
    from hisa_author import orchestrator
    from hisa_author.hisa_topk_fused import hisa_topk_coord_transform_fused

    k, scales = gather()
    n = len(k)
    if n <= 2048:
        ids = torch.arange(2048, dtype=torch.int32, device=q.device)
        out.copy_(torch.where(ids < ends[:, None], ids, -1))
        return
    starts = torch.zeros_like(ends)
    pooled = (n + 7) // 8
    per_row = 4 * (pooled + 1024 + 8192 + 4096)
    # Bound both the temporary matrices and the kernel's signed int32 row offsets.
    step = min(len(q), ((1 << 31) - (1 << 24)) // (pooled + 512))
    peak = 132 * pooled + len(q) * per_row
    if peak >= 32_000_000:
        free, _ = torch.cuda.mem_get_info(q.device)
        if peak > free // 2:
            step = max(1, min(step, free // (2 * per_row)))
    for i in range(0, len(q), step):
        section = slice(i, i + step)
        logits, blocks = orchestrator.fp8_native_hierarchy_mqa_logits(
            q[section], (k, scales), w[section], starts[section], ends[section], 8, 1024
        )
        hisa_topk_coord_transform_fused(
            logits, blocks, 8, ks=starts[section], ke=ends[section], out=out[section]
        )
