"""Single-request SGLang prefill hooks. Decode always uses the serving backend."""

import gc
import importlib
import importlib.util
import os
import sys
from functools import lru_cache, wraps
from pathlib import Path

from serving_bench.baselines import lisa, hisa
from serving_bench.protocol import CONTEXTS, MODELS, parse_request, write_json

ROOT = Path(__file__).resolve().parents[2]
WORK = Path(os.environ["DOSAPP_BENCH_DIR"])
MODEL = os.environ["DOSAPP_MODEL"]
CHUNK = int(os.environ["DOSAPP_CHUNK"])
HEADS, LAYERS, LAST = MODELS[MODEL]
OBSERVER = os.environ.get("DOSAPP_OBSERVER")
PACKAGES = {}
CURRENT = None
GENERATION = None


def load_selector(variant):
    """Keep the original and short-context implementations in separate namespaces."""
    if variant not in PACKAGES:
        path = (ROOT / "implementation" / variant / "python" / "sglang" /
                "srt/layers/attention/dsa/dosa_plus/__init__.py")
        spec = importlib.util.spec_from_file_location("bench_" + variant, path)
        package = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = package
        spec.loader.exec_module(package)
        PACKAGES[variant] = package
    return PACKAGES[variant]


@lru_cache
def observer():
    name, fn = OBSERVER.split(":")
    return getattr(importlib.import_module(name), fn)


def rank():
    import torch.distributed as dist

    if dist.get_world_size() != 8:
        raise RuntimeError("The serving protocol needs eight independent ranks")
    return dist.get_rank()


def install_scheduler(module):
    original = module.Scheduler.flush_cache

    @wraps(original)
    def flush_cache(self, *args, **kwargs):
        global GENERATION
        result = original(self, *args, **kwargs)
        generation = WORK / "generation"
        if result is not False and generation.exists():
            label = generation.read_text().strip()
            if label and label != GENERATION:
                import torch

                for package in PACKAGES.values():
                    package.clear_cache(drop_arena=True)
                    package.run_deferred_cleanup()
                lisa.cache_clear()
                gc.collect()
                torch.cuda.empty_cache()
                GENERATION = label
                worker = rank()
                write_json(WORK / "flush" / label / f"{worker}.json", {"rank": worker})
        return result

    module.Scheduler.flush_cache = flush_cache


def dsa_backends(root):
    """Find the DSA backend inside a hybrid attention backend."""
    pending, seen = [root], set()
    while pending:
        obj = pending.pop()
        if obj is None or id(obj) in seen:
            continue
        seen.add(id(obj))
        if hasattr(obj, "use_fused_topk"):
            yield obj
        for name in ("dsa_backend", "prefill_backend", "decode_backend", "backend", "_active_backend"):
            pending.append(getattr(obj, name, None))


class Run:
    def __init__(self, request):
        self.request = request
        self.fused = request.method == "native" and not (request.mode == "quality" and OBSERVER)
        self.producer_layers = set()
        self.targets = {}
        self.events = None
        self.selector = None
        self.captured = False
        if request.method == "dosapp":
            package = load_selector(request.variant)
            config = package.DoSAPlusConfig(
                heads=HEADS, target=request.target, chunk_size=CHUNK,
                use_graph=True, persist=True, max_cached=560, last_layer=LAST,
            )
            self.selector = package.DoSAPlusSelector(config, total_tokens=request.total, rid=request.rid)

    def select(self, indexer, fb, layer, q, w, metadata, out, stock):
        import torch
        from sglang.srt.model_executor.forward_context import get_token_to_kv_pool

        req = self.request
        if bool(metadata.force_unfused_topk) == self.fused:
            raise RuntimeError("SGLang prepared the wrong top-k coordinate system")
        n, rows = int(fb.seq_lens_cpu[0]), int(fb.extend_seq_lens_cpu[0])
        if rows != min(CHUNK, req.total - (n - rows)):
            raise RuntimeError(f"Unexpected prefill shape at K={n}, Q={rows}, chunk={CHUNK}")
        if (indexer.n_heads, indexer.head_dim, indexer.index_topk) != (HEADS, 128, 2048):
            raise RuntimeError("Unexpected indexer geometry")
        if indexer.num_init_tokens or indexer.num_local_tokens or fb.attn_cp_metadata is not None:
            raise RuntimeError("The benchmark requires a contiguous, unsharded causal prefill")
        self.producer_layers.add(layer)
        if self.events is not None:
            self.events[1].record()
        capture = (req.mode == "capture" and n == req.total
                   and layer == int(os.environ["DOSAPP_CAPTURE_LAYER"]) and rank() == 0)
        observe = req.mode == "quality" and req.method == "native" and OBSERVER
        if req.method == "native":
            result = stock()
            if self.events is not None:
                self.events[2].record()
            if not capture and not observe:
                return result

        pool = get_token_to_kv_pool()
        table = metadata.get_page_table_64()
        if pool.page_size != 64 or len(table) != 1:
            raise RuntimeError("Expected one request with a 64-key page table")
        qr = q[:rows].contiguous()
        wr = w[:rows].reshape(rows, HEADS).contiguous()
        ends = causal_ends(q.device)[n - rows:n]

        def gather():
            keys, scales = pool.get_index_k_scale_buffer(
                layer, metadata.get_indexer_seq_len(), table, n, n
            )
            return keys.view(torch.float8_e4m3fn).reshape(n, 128), scales.view(torch.float32).reshape(n)

        if capture:
            from kernel_bench.capture import save_prefill

            save_prefill(WORK / "captures", MODEL, qr, wr, ends, layer=layer, n=n, gather=gather)
            self.captured = True
            return result
        if observe:
            keys, scales = gather()
            replacement = observer()(rid=req.rid, model=MODEL, layer=layer, q=qr, w=wr, k=keys, scales=scales,
                       ends=ends, ids=result[:rows], n=n, total=req.total, rank=rank(),
                       forward_batch=fb, indexer=indexer, metadata=metadata)
            if replacement is not None:
                if (replacement.shape != (rows, 2048) or replacement.dtype != torch.int32
                        or replacement.device != result.device):
                    raise ValueError("The observer must return logical int32[rows,2048] on the indexer device")
                result[:rows].copy_(replacement)
            return result

        destination = out if out is not None else torch.empty((len(q), 2048), dtype=torch.int32, device=q.device)
        target = destination[:rows]
        if len(destination) > rows:
            destination[rows:].fill_(-1)
        if req.method == "dosapp":
            pages = indexer._get_index_k_read_buffer(pool, layer)
            if pages.dtype != torch.uint8 or not pages.is_contiguous() or pages.numel() % 8448:
                raise RuntimeError("Expected contiguous 8448-byte FP8 index pages")
            self.selector.select_paged(
                qr, wr, ends, layer=layer, n=n, query_start=n - rows,
                pages=pages.view(-1, 8448), table=table[0].contiguous(), out=target,
            )
        elif req.method == "lisa":
            lisa().select(qr, wr, ends, n=n, gather=gather, out=target)
        else:
            hisa(qr, wr, ends, gather, target)
        if self.events is not None:
            self.events[2].record()
        return destination

    def profile(self, fb, layer, forward):
        """Replay a real layer with its incoming HOT history restored before each repeat."""
        import torch

        n = int(fb.seq_lens_cpu[0])
        if self.request.mode != "indexer" or n not in CONTEXTS:
            return forward()
        sel = self.selector
        key = (self.request.rid, layer)
        prior = sel.priors.get(key) if sel is not None else None
        records = []
        for _ in range(4):
            if sel is not None:
                if prior is None:
                    sel.priors.pop(key, None)
                else:
                    sel._store_prior(*key, prior[0].clone(), prior[1])
            events = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
            self.events = events
            try:
                events[0].record()
                result = forward()
                events[3].record()
            finally:
                self.events = None
            if layer not in self.producer_layers:
                return result
            records.append(events)
        self.targets.setdefault(n, {})[layer] = records
        return result

    def finish(self):
        import torch

        req = self.request
        if req.mode == "quality" and req.total > 2048 and rank() == 0:
            if len(self.producer_layers) != LAYERS:
                raise RuntimeError(f"Expected {LAYERS} index layers, saw {len(self.producer_layers)}")
            write_json(WORK / "quality" / f"{req.rid}.route.json",
                       dict(model=MODEL, method=req.method, target=req.target))
        if req.mode in ("warm", "indexer", "capture"):
            worker = rank()
            if len(self.producer_layers) != LAYERS:
                raise RuntimeError(f"Expected {LAYERS} producing layers, saw {len(self.producer_layers)}")
            if req.mode == "capture" and worker == 0 and not self.captured:
                raise RuntimeError("Capture layer did not execute")
            report = dict(rid=req.rid, model=MODEL, method=req.method, variant=req.variant,
                          target=req.target, chunk=CHUNK, rank=worker, fused=self.fused,
                          layers=sorted(self.producer_layers), captured=self.captured)
            if self.selector is not None:
                report["stats"] = dict(self.selector.stats)
            if req.mode == "indexer":
                torch.cuda.current_stream().synchronize()
                report["targets"] = {
                    n: {layer: {"indexer": [e[0].elapsed_time(e[3]) for e in records],
                                "selector": [e[1].elapsed_time(e[2]) for e in records]}
                        for layer, records in layers.items()}
                    for n, layers in self.targets.items()
                }
            write_json(WORK / "receipts" / req.rid / f"{worker}.json", report)
        if self.selector is not None:
            self.selector.reset()


@lru_cache
def causal_ends(device):
    import torch

    return torch.arange(1, (1 << 20) + 1, dtype=torch.int32, device=device)


def install_runner(module):
    original = module.ModelRunner.forward

    @wraps(original)
    def forward(self, forward_batch, *args, **kwargs):
        global CURRENT
        fb = forward_batch
        rids = getattr(fb, "rids", None)
        if not rids or not fb.forward_mode.is_extend() or not str(rids[0]).startswith("dpp-"):
            return original(self, fb, *args, **kwargs)
        if len(rids) != 1:
            raise RuntimeError("Run one benchmark request at a time")
        rid = str(rids[0])
        if CURRENT is None or CURRENT.request.rid != rid:
            CURRENT = Run(parse_request(rid))
        saved = [(b, b.use_fused_topk) for b in dsa_backends(self.attn_backend)]
        if not saved:
            raise RuntimeError("Missing DSA attention backend")
        previous = os.environ["SGLANG_DSA_FUSE_TOPK"]
        os.environ["SGLANG_DSA_FUSE_TOPK"] = "1" if CURRENT.fused else "0"
        for b, _ in saved:
            b.use_fused_topk = CURRENT.fused
        try:
            result = original(self, fb, *args, **kwargs)
            if int(fb.seq_lens_cpu[0]) == CURRENT.request.total:
                CURRENT.finish()
                CURRENT = None
            return result
        finally:
            for b, value in saved:
                b.use_fused_topk = value
            os.environ["SGLANG_DSA_FUSE_TOPK"] = previous

    module.ModelRunner.forward = forward


def install_indexer(module):
    cls = module.Indexer
    original, original_forward = cls._get_topk_ragged, cls.forward_cuda

    @wraps(original)
    def ragged(self, enable_dual_stream, forward_batch, layer_id, q_fp8, weights, metadata, topk_result=None):
        def stock():
            return original(self, enable_dual_stream, forward_batch, layer_id, q_fp8, weights, metadata, topk_result)

        if CURRENT is None:
            return stock()
        return CURRENT.select(self, forward_batch, int(layer_id), q_fp8, weights, metadata, topk_result, stock)

    @wraps(original_forward)
    def forward_cuda(self, x, q_lora, positions, forward_batch, layer_id, return_indices=True):
        def call():
            return original_forward(self, x, q_lora, positions, forward_batch, layer_id, return_indices)

        if CURRENT is None or CURRENT.request.mode != "indexer":
            return call()
        return CURRENT.profile(forward_batch, int(layer_id), call)

    cls._get_topk_ragged = ragged
    cls.forward_cuda = forward_cuda
