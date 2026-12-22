"""SGLang's paged index-key gather, native FP8 MQA and fused Top-k."""

import deep_gemm
import torch
from sgl_kernel import fast_topk_transform_fused, fast_topk_transform_ragged_fused
from sglang.kernels.ops.attention.dsa.index_buf_accessor import GetKAndS

from kernel_bench.capture import TOTAL

# The original single-device replay uses the serving memory fraction to
# determine when to split the logits matrix along its query dimension.
MEM_FRACTION = {"glm": 0.92, "ds": 0.849, "dots3": 0.80}
TOPK = 2048


class PagedCache:
    page_size = 64
    index_head_dim = 128
    quant_block_size = 128

    def __init__(self, k, scales):
        self.device = k.device
        self.pages = torch.zeros((TOTAL // 64, 8448), device=k.device, dtype=torch.uint8)
        pages = self.pages[:len(k) // 64]
        pages[:, :8192].copy_(k.view(torch.uint8).reshape(-1, 8192))
        pages[:, 8192:].copy_(scales.view(torch.uint8).reshape(-1, 256))
        self.table = torch.arange(TOTAL // 64, dtype=torch.int32, device=k.device)
        self.token_table = torch.arange(TOTAL, dtype=torch.int32, device=k.device).view(1, -1)
        self.ends = torch.arange(1, TOTAL + 1, dtype=torch.int32, device=k.device)
        self.starts = torch.zeros(32768, dtype=torch.int32, device=k.device)
        self.cu_q = torch.arange(32769, dtype=torch.int32, device=k.device)
        self.length = torch.full((1,), len(k), dtype=torch.int32, device=k.device)

    def gather(self, n):
        return GetKAndS.execute(
            self, self.pages, page_indices=self.table[None, :(n + 63) // 64],
            seq_len_tensor=self.length, seq_len_sum=n, max_seq_len=n,
        )


def native_call(cache, model, q, weights, ends, n, out):
    """Bind metadata only. Each invocation gathers and scores all visible keys."""
    rows = len(q)
    total = torch.cuda.get_device_properties(q.device).total_memory
    free = int(total * (1.0 - MEM_FRACTION[model]))
    budget = max(1, min(int(0.2 * free), int(0.3 * total)))
    split = rows * n >= 8_000_000 and rows * n * 4 > budget
    step = max(1, budget // (n * 4)) if split else rows
    if split and q.shape[1] == 32:
        wave = 4 * deep_gemm.get_num_sms()
        if 0 < wave <= step:
            step = step // wave * wave
    single = torch.tensor([0, rows], device=q.device, dtype=torch.int32)

    def run():
        key, scale = cache.gather(n)
        kv = key.view(torch.float8_e4m3fn).reshape(n, 128), scale.view(torch.float32).reshape(n)
        for a in range(0, rows, step):
            b = min(a + step, rows)
            lo, hi = cache.starts[a:b], ends[a:b]
            logits = deep_gemm.fp8_mqa_logits(q[a:b], kv, weights[a:b], lo, hi, clean_logits=False)
            if model == "dots3":
                result = fast_topk_transform_ragged_fused(
                    score=logits, lengths=hi, topk_indices_offset=lo, topk=TOPK, row_starts=lo)
            else:
                table = cache.token_table[:, :n]
                result = fast_topk_transform_fused(
                    score=logits, lengths=hi, topk=TOPK, row_starts=lo,
                    page_table_size_1=table.expand(b - a, -1) if split else table,
                    cu_seqlens_q=cache.cu_q[:b - a + 1] if split else single)
            out[a:b].copy_(result)
            del logits, result

    return run
