"""Measure Figure 5 selectors on locally captured, post-quantization tensors."""

import argparse
import csv
import importlib.util
import json
import statistics
import sys
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from kernel_bench.capture import CHUNKS, CONTEXTS, HEADS, HISTORY, TOTAL, load_prefill  # noqa: E402


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--captures", required=True, type=Path, help="Root of the local capture tree")
    parser.add_argument("--out", required=True, type=Path, help="Output directory for CSV and raw timings")
    parser.add_argument("--models", default="glm,ds,dots3", help="Comma-separated model labels")
    parser.add_argument("--contexts", default=",".join(map(str, CONTEXTS)), help="Key counts in tokens")
    parser.add_argument("--chunks", default=",".join(map(str, CHUNKS)), help="Query counts in tokens")
    parser.add_argument("--methods", default="folded", help="folded, lisa or folded,lisa (each includes native)")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--warmups", type=int, help="Override the DoSA++ warm-up count")
    parser.add_argument("--repeats", type=int, help="Override the DoSA++ measurement count")
    args = parser.parse_args(argv)
    for name, options in (("models", HEADS), ("methods", ("folded", "lisa")),
                          ("contexts", CONTEXTS), ("chunks", CHUNKS)):
        choices = {str(v): v for v in options}
        items = getattr(args, name).split(",")
        if len(set(items)) != len(items) or any(i not in choices for i in items):
            parser.error(f"--{name} expects distinct choices from {','.join(choices)}")
        setattr(args, name, [choices[i] for i in items])
    if any(n is not None and n < 1 for n in (args.warmups, args.repeats)):
        parser.error("Warm-ups and repeats must be positive.")
    return args


@lru_cache(None)
def implementation(name):
    """Load each selector as an isolated package alongside stock SGLang."""
    tree = ROOT / "implementation" / ("original" if name == "original" else f"src/{name}")
    path = tree / "python/sglang/srt/layers/attention/dsa/dosa_plus/__init__.py"
    spec = importlib.util.spec_from_file_location(f"_figure5_{name}", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def measure(calls, warmups, repeats, restore=None):
    """Cycle three folded arms. The LISA sweep times the two methods in blocks."""
    import torch

    names = list(calls)
    samples = {name: [] for name in names}
    if restore is None:
        schedule = (name for name in names for _ in range(warmups + repeats))
    else:
        schedule = (names[(r + i) % len(names)]
                    for r in range(warmups + repeats) for i in range(len(names)))
    for name in schedule:
        if restore is not None and name != "native":
            restore(name)
        torch.cuda.synchronize()
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        begin.record()
        calls[name]()
        end.record()
        end.synchronize()
        samples[name].append(begin.elapsed_time(end))
    return {name: values[warmups:] for name, values in samples.items()}


def legal_ids(out, ends):
    """Validate causal counts, bounds and uniqueness outside the event interval."""
    import torch

    valid = out >= 0
    ids = out.sort(dim=1).values
    return (torch.equal(valid.sum(1), ends.clamp_max(2048).long())
            and bool((out < ends[:, None]).all())
            and not bool(((ids[:, 1:] == ids[:, :-1]) & (ids[:, 1:] >= 0)).any()))


def folded_point(args, model, n, q, weights, ends, history, cache, native):
    import torch

    short = n <= 65536
    route = "folded" if short else "long"
    target = 6000 if n == 32768 else 12288
    warmups = args.warmups or (5 if short else 4)
    repeats = args.repeats or (47 if short else 15)
    rows, start = len(q), n - len(q)
    packages = {"original": implementation("original"), "folded": implementation(route)}
    selectors, priors, outputs = {}, {}, {}
    calls = {"native": native}
    rid, layer = "replay", 0

    def restore(name):
        selector = selectors[name]
        if start:
            prior, bound = priors[name]
            selector._store_prior(rid, layer, prior.clone(), bound)
        else:
            selector.priors.clear()

    try:
        for name, pkg in packages.items():
            cfg = pkg.DoSAPlusConfig(heads=HEADS[model], chunk_size=rows, target=target,
                                     use_graph=True, persist=True)
            selector = pkg.DoSAPlusSelector(cfg, total_tokens=TOTAL, rid=rid)
            selectors[name] = selector
            if start:
                selector.update_prior(layer, start, history, dev=q.device)
                prior, bound = selector.priors[rid, layer]
                priors[name] = prior.clone(), bound
            outputs[name] = torch.empty((rows, 2048), dtype=torch.int32, device=q.device)

            def select(s=selector, out=outputs[name]):
                s.select_paged(q, weights, ends, layer=layer, n=n, query_start=start,
                               pages=cache.pages, table=cache.table, out=out, build_prior=True)

            calls[name] = select
        samples = measure(calls, warmups, repeats, restore)
        medians = {key: statistics.median(vals) for key, vals in samples.items()}
        ref, test = "original", "folded"
        cores = {}
        for name, pkg in packages.items():
            slot, = sys.modules[pkg.__name__ + ".selector"]._CACHE.values()
            cores[name] = slot.core
        mismatch = (outputs[ref].sort(1).values != outputs[test].sort(1).values).any(1)
        checks = {
            "same_selection": not bool(mismatch.any()),
            "same_errors": torch.equal(cores[ref].error, cores[test].error),
            "same_recovery": torch.equal(cores[ref].replay_work, cores[test].replay_work),
            "valid_ids": all(legal_ids(out, ends) for out in outputs.values()),
            "graph_replayed": all(s.stats["graph"] >= repeats for s in selectors.values()),
        }
        if start:
            checks["same_prior"] = (priors[ref][1] == priors[test][1]
                                    and torch.equal(priors[ref][0], priors[test][0]))
        if n < TOTAL:
            p0, b0 = selectors[ref].priors[rid, layer]
            p1, b1 = selectors[test].priors[rid, layer]
            checks["same_next_prior"] = b0 == b1 and torch.equal(p0, p1)
        return dict(target=target, implementation=route, warmups=warmups, repeats=repeats,
                    samples_ms=samples, median_ms=medians, checks=checks,
                    mismatch_rows=int(mismatch.sum().item()),
                    error_rows=int(cores[test].error.ne(0).sum().item()))
    finally:
        for s in selectors.values():
            s.reset()
        for pkg in packages.values():
            pkg.clear_cache(drop_arena=True)


def lisa_point(n, q, weights, ends, cache, native):
    import torch
    from kernel_bench.lisa import ThresholdSelector

    selector = ThresholdSelector()
    out = torch.empty((len(q), 2048), device=q.device, dtype=torch.int32)

    def run():
        selector.select(q, weights, ends, n=n, gather=lambda: cache.gather(n), out=out)

    samples = measure({"native": native, "lisa": run}, 2, 5)
    return dict(implementation="lisa_threshold", warmups=2, repeats=5,
                samples_ms=samples, median_ms={k: statistics.median(v) for k, v in samples.items()},
                checks={"valid_ids": legal_ids(out, ends)})


def point(args, model, n, rows, method):
    import torch
    from kernel_bench.native import PagedCache, native_call

    device = torch.device("cuda", args.device)
    pool, wp, k, scales, metadata = load_prefill(args.captures, model, n, device)
    cache = PagedCache(k, scales)
    del k, scales
    start = n - rows
    q, weights, ends = pool[-rows:], wp[-rows:], cache.ends[start:n]
    output = torch.empty((rows, 2048), dtype=torch.int32, device=device)
    native = native_call(cache, model, q, weights, ends, n, output)
    if method == "folded":
        history = None
        if start:
            history = torch.empty((HISTORY, 2048), dtype=torch.int32, device=device)
            cache.length.fill_(start)
            native_call(cache, model, pool[:HISTORY], wp[:HISTORY],
                        cache.ends[start - HISTORY:start], start, history)()
            cache.length.fill_(n)
        result = folded_point(args, model, n, q, weights, ends, history, cache, native)
    else:
        result = lisa_point(n, q, weights, ends, cache, native)
    result.update(model=model, context=n, chunk=rows, heads=HEADS[model], capture=metadata,
                  torch_version=str(torch.__version__), cuda_version=torch.version.cuda)
    return result


def csv_row(result, raw_file):
    row = {key: result[key] for key in ("model", "chunk", "context")}
    if "target" in result:
        med = result["median_ms"]
        row.update(target=result["target"], source_arm="candidate",
                   native_ms=med["native"], folded_ms=med["folded"],
                   speedup=med["native"] / med["folded"], raw_file=str(raw_file))
    else:
        for name in ("native", "lisa"):
            for i, value in enumerate(result["samples_ms"][name], 1):
                row[f"{name}_{i}_ms"] = value
    return row


def main():
    args = arguments()
    import torch

    torch.cuda.set_device(args.device)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "raw").mkdir(exist_ok=True)
    failed = False
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        for method in args.methods:
            writer = None
            with (args.out / f"indexer_{method}.csv").open("w", newline="") as report:
                for model in args.models:
                    for n in args.contexts:
                        for rows in args.chunks:
                            result = point(args, model, n, rows, method)
                            raw = Path("raw") / f"{method}-{model}-{n}-{rows}.json"
                            (args.out / raw).write_text(json.dumps(result, indent=2) + "\n")
                            row = csv_row(result, raw)
                            if not all(result["checks"].values()):
                                print(f"FAILED {raw}: {result['checks']}", flush=True)
                                failed = True
                                continue
                            if writer is None:
                                writer = csv.DictWriter(report, fieldnames=list(row))
                                writer.writeheader()
                            writer.writerow(row)
                            report.flush()
                            ratio = result["median_ms"]["native"] / result["median_ms"][method]
                            print(f"{model} K={n} Q={rows} {method}: {ratio:.3f}x", flush=True)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
