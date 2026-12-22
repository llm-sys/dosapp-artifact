"""Evaluate the same query on a native trajectory, using real attention logits."""
import json
import os
from functools import wraps
from pathlib import Path

import torch

from serving_bench.protocol import MODELS, write_json
from .selectors import K, anchor_baselines, folded, resmisa

DOTS = (0, 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41, 45)
_current = None


def donor(model, layer, period):
    ids = DOTS if model == "dots3" else range(61)
    i = ids.index(layer)
    return ids[1 + (i - 1) // period * period] if i else 0


def mass(query, cache, physical, scaling, ids):
    """Per-head selected mass / oracle mass. Softmax normalizers cancel."""
    logits = torch.empty(len(query), len(physical), device=query.device, dtype=torch.float64)
    query = query.double()
    for start in range(0, len(physical), 8192):
        block = physical[start:start + 8192].long()
        key = cache[block].reshape(len(block), -1)
        logits[:, start:start + len(block)] = (query @ key.double().T) * scaling
    weights = (logits - logits.amax(1, keepdim=True)).exp_()
    oracle = weights.topk(ids.shape[1], sorted=False).values.sum(1)
    return torch.stack([weights.index_select(1, row.long()).sum(1) / oracle for row in ids])


def _install_attention():
    from sglang.srt.layers.radix_attention import RadixAttention
    original = RadixAttention.forward

    @wraps(original)
    def forward(self, q, k, v, forward_batch, *args, **kwargs):
        output = original(self, q, k, v, forward_batch, *args, **kwargs)
        if _current.pending is not None and _current.pending[0] == self.layer_id:
            _current.after(self, q, forward_batch, kwargs.get("q_rope"))
        return output

    RadixAttention.forward = forward


class Trajectory:
    def __init__(self, rid, model, rank):
        self.rid, self.model, self.rank = rid, model, rank
        folder = Path(os.environ["DOSAPP_BENCH_DIR"]) / "quality"
        path = folder / f"{rid}.json"
        self.control = json.loads(path.read_text())
        self.output = folder / f"{rid}.result.json"
        self.prior, self.masks, self.stats = {}, {}, {}
        self.pending = None

    def select_chunk(self, layer, q, w, k, scales, ends, target):
        """Run the serving selector on the intact chunk with the preceding native votes."""
        from dosapp_worker import load_selector

        n = len(k)
        start = n - len(q)
        package = load_selector("ttft" if n <= 32768 else "original")
        config = package.DoSAPlusConfig(heads=q.shape[1], target=target,
                                        chunk_size=len(q), persist=True, use_graph=True)
        selector = package.DoSAPlusSelector(config, total_tokens=n, rid=self.rid)
        if start:
            selector.update_prior(layer, start, self.prior.get(layer), dev=q.device)
        out = torch.empty((len(q), K), dtype=torch.int32, device=q.device)
        selector.select_dense(q, w, k, scales, ends, layer=layer, n=n, query_start=start,
                              out=out, build_prior=False)
        return out

    def turns(self, layer, q, w, k, scales, ends, ids, n, last):
        if self.rank:
            return
        start = n - len(q)
        chunk = None
        for position in self.control["positions"]:
            if not start <= position < n:
                continue
            truth = ids[position - start]
            if position + 1 <= K:
                scores = {"lisa": 1.0, "dosapp": 1.0}
            else:
                keys = k.float() * scales[:, None]
                anchor = position - start
                if chunk is None:
                    chunk = self.select_chunk(layer, q, w, k, scales, ends, 12288)
                ours = chunk[anchor]
                baseline = anchor_baselines(q[anchor].float(), w[anchor], keys, position + 1)["lisa"]
                scores = {m: torch.isin(v, truth).float().mean().item()
                          for m, v in (("lisa", baseline), ("dosapp", ours))}
            self.stats.setdefault(position, {})[layer] = scores
        self.prior[layer] = ids[-1536:].clone()
        if last and layer == MODELS[self.model][2]:
            write_json(self.output, self.stats)

    def index(self, layer, q, w, k, scales, ends, ids, n, total):
        ctl = self.control
        if not ctl:
            return
        method = ctl["method"]
        last = n == total
        if ctl.get("positions"):
            return self.turns(layer, q, w, k, scales, ends, ids, n, last)
        if not ctl.get("recall"):
            if method.startswith("cache"):
                source = donor(self.model, layer, int(method[-1]))
                if source == layer:
                    self.masks = {layer: ids.clone()}
                out = self.masks[source]
            else:
                keys = k.float() * scales[:, None]
                if method == "resmisa":
                    out = resmisa(q.float(), w, keys, ends, ids)
                else:
                    out = folded(q.float(), w, keys, ends, self.prior.get(layer), ids,
                                 target=ctl["target"], global_count=ctl["global_count"])
                    self.prior[layer] = out[-1536:].clone()
            if last and layer == MODELS[self.model][2] and self.rank == 0:
                write_json(self.output, {"method": method})
            return out

        position = ctl["question_position"]
        start = n - len(q)
        if position >= n:
            if self.rank == 0:
                self.prior[layer] = ids[-1536:].clone()
            return
        if position < start:
            return

        anchor = position - start
        visible = position + 1
        if ctl["allocations"]:
            methods = [f"g{g}_{b}" for b in (6000, 12288) for g in (4, 3, 2, 1)]
        elif ctl["paired"]:
            methods = ["dosapp"]
        else:
            methods = ["lisa", "hisa", "resmisa", "dosapp"]
            if self.model != "glm":
                methods.append("cache2")
            if self.model == "ds":
                methods.append("cache4")
        methods.insert(0, "native")
        packed = torch.empty((len(methods), min(visible, K)), device=q.device, dtype=torch.int32)
        if self.rank == 0:
            truth = ids[anchor][ids[anchor] >= 0].clone()
            self.masks[layer] = truth
            selected = dict.fromkeys(methods, truth)
            if visible > K:
                if "lisa" in methods:
                    keys = k.float() * scales[:, None]
                    x = q.float()
                    selected.update(anchor_baselines(x[anchor], w[anchor], keys, visible))
                    selected["resmisa"] = resmisa(x, w, keys, ends, ids, anchor)[anchor]
                    for name in methods:
                        if name.startswith("cache"):
                            selected[name] = self.masks[donor(self.model, layer, int(name[-1]))]
                if ctl["allocations"]:
                    keys = k.float() * scales[:, None]
                    x = q.float()
                    for name in methods[1:]:
                        g, budget = map(int, name[1:].split("_"))
                        selected[name] = folded(x, w, keys, ends, self.prior.get(layer), ids,
                                                target=budget, global_count=g, anchor=anchor)[anchor]
                else:
                    selected["dosapp"] = self.select_chunk(layer, q, w, k, scales, ends, ctl["target"])[anchor]
            packed.copy_(torch.stack([selected[m] for m in methods]))
        torch.distributed.broadcast(packed, src=0)
        self.pending = layer, anchor, visible, methods, packed

    def after(self, attn, q, fb, rope):
        from sglang.srt.model_executor.forward_context import get_token_to_kv_pool, get_attn_backend

        layer, row, n, methods, packed = self.pending
        self.pending = None
        heads = attn.tp_q_head_num
        query = q[row].reshape(heads, -1)
        if rope is not None:
            query = torch.cat((query, rope[row].reshape(heads, -1)), dim=-1)
        cache = get_token_to_kv_pool().get_key_buffer(layer)
        if cache.dtype != torch.bfloat16 or query.shape[-1] != 576:
            raise RuntimeError("Use BF16 MLA cache and the absorbed query with RoPE for mass recall")
        table = get_attn_backend().req_to_token_pool.req_to_token
        physical = table[fb.req_pool_indices[0].long(), :n]
        ratios = mass(query, cache, physical, attn.scaling, packed).sum(1)
        torch.distributed.all_reduce(ratios)
        if self.rank == 0:
            ratios /= heads * torch.distributed.get_world_size()
            self.stats[layer] = {
                name: [torch.isin(ids, packed[0]).float().mean().item(), fraction]
                for name, ids, fraction in zip(methods, packed, ratios.tolist())
            }
            if layer == MODELS[self.model][2]:
                write_json(self.output, self.stats)


@torch.no_grad()
def observe(*, rid, model, rank, layer, q, w, k, scales, ends, ids, n, total, **kwargs):
    global _current
    if _current is None:
        _install_attention()
    if _current is None or _current.rid != rid:
        _current = Trajectory(rid, model, rank)
    return _current.index(layer, q, w, k, scales, ends, ids, n, total)
