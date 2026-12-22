"""Collect Figure 4 TTFT, Section 5.1 layer timings or native activation packets."""

import argparse
import csv
import http.client
import json
import statistics
import time
import uuid
from pathlib import Path
from urllib.parse import urlsplit

from protocol import (
    CHUNKS, CONTEXTS, METHODS, MODELS, TTFT_CONTEXTS, aggregate_indexer,
    parse_request, request_id, write_json,
)


def connection(url):
    parsed = urlsplit(url)
    if parsed.scheme not in ("http", "https") or parsed.path not in ("", "/"):
        raise ValueError("Pass the HTTP(S) origin of the dedicated SGLang server")
    transport = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
    return transport(parsed.hostname, parsed.port, timeout=3600)


def flush(url):
    conn = connection(url)
    try:
        conn.request("POST", "/flush_cache?timeout=30", body=b"{}", headers={"Content-Type": "application/json"})
        response = conn.getresponse()
        response.read()
        if response.status != 200:
            raise RuntimeError(f"Cache flush failed with HTTP {response.status}")
    finally:
        conn.close()


def rank_reports(folder, timeout=120):
    files = [folder / f"{i}.json" for i in range(8)]
    deadline = time.monotonic() + timeout
    while not all(path.is_file() for path in files):
        if time.monotonic() >= deadline:
            missing = [p.stem for p in files if not p.is_file()]
            raise TimeoutError(f"Missing ranks {missing} in {folder}. Check worker hooks and the shared directory")
        time.sleep(0.2)
    reports = [json.loads(p.read_text()) for p in files]
    if [report["rank"] for report in reports] != list(range(8)):
        raise ValueError("Invalid rank receipts")
    return reports


def clear_method(args):
    # Workers drop their selector graphs once per group, outside every timed request.
    generation = args.work_dir / "generation"
    label = uuid.uuid4().hex
    tmp = generation.with_suffix(".tmp")
    tmp.write_text(label)
    tmp.replace(generation)
    flush(args.url)
    rank_reports(args.work_dir / "flush" / label)
    return label


def generate(url, ids, req, model):
    sampling = {"temperature": 0}
    if model == "dots3":
        sampling.update(max_new_tokens=2, min_new_tokens=2)
    else:
        sampling.update(max_new_tokens=1, ignore_eos=True)
    body = json.dumps(dict(input_ids=ids, rid=req.rid, stream=True, sampling_params=sampling),
                      separators=(",", ":")).encode()
    conn = connection(url)
    first_ms = None
    meta = {}
    done = False
    try:
        start = time.perf_counter_ns()
        conn.request("POST", "/generate", body, {"Content-Type": "application/json"})
        response = conn.getresponse()
        if response.status != 200:
            raise RuntimeError(f"Generation failed with HTTP {response.status} for {req.rid}")
        for line in response:
            arrived = time.perf_counter_ns()
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                done = True
                break
            event = json.loads(data)
            if event.get("error") or (event.get("meta_info", {}).get("finish_reason") or {}).get("type") == "abort":
                raise RuntimeError(f"Generation aborted for {req.rid}")
            meta.update(event.get("meta_info", {}))
            if first_ms is None and (event.get("output_ids") or meta.get("completion_tokens", 0) > 0):
                first_ms = (arrived - start) / 1e6
    finally:
        conn.close()
    if first_ms is None or not done:
        raise RuntimeError(f"Incomplete stream for {req.rid}")
    counters = {k: meta.get(k) for k in ("prompt_tokens", "cached_tokens", "num_retractions", "completion_tokens")}
    if (counters["prompt_tokens"] != req.total or counters["cached_tokens"] != 0
            or counters["num_retractions"] != 0 or counters["completion_tokens"] != sampling["max_new_tokens"]):
        raise RuntimeError(f"Invalid measurement for {req.rid}: {counters}")
    return {"rid": req.rid, "first_token_ms": first_ms, **counters}


def measure(args, ids, method):
    generation = clear_method(args)

    def request(mode):
        target = args.target if method == "dosapp" else None
        req = parse_request(request_id(mode, method, len(ids), target=target))
        flush(args.url)
        sample = generate(args.url, ids, req, args.model)
        info = dict(model=args.model, method=method, variant=req.variant, target=req.target,
                    chunk=args.chunk, context=req.total)
        write_json(args.work_dir / "samples" / f"{req.rid}.json",
                   dict(**sample, **info, mode=mode, generation=generation))
        reports = []
        if mode != "ttft":
            reports = rank_reports(args.work_dir / "receipts" / req.rid)
            for report in reports:
                if (report["rid"] != req.rid or any(report[k] != v for k, v in info.items() if k != "context")
                        or report["fused"] != (method == "native")
                        or len(report["layers"]) != MODELS[args.model][1]
                        or report.get("stats", {}).get("prior_miss", 0)):
                    raise RuntimeError(f"Invalid route on rank {report['rank']} for {req.rid}")
        return info, round(sample["first_token_ms"], 2), reports

    if args.mode == "ttft":
        info, warm, _ = request("warm")
        values = [request("ttft")[1] for _ in range(3)]
        return [dict(**info, warm_ms=warm, trial_1_ms=values[0], trial_2_ms=values[1],
                     trial_3_ms=values[2], median_ms=statistics.median(values))]

    info, _, reports = request(args.mode)
    if args.mode == "capture":
        if not reports[0]["captured"]:
            raise RuntimeError("Rank zero did not capture activations")
        print(f"Captured {args.model} at {len(ids)} tokens")
        return []
    summary = aggregate_indexer(reports, model=args.model, chunk=args.chunk, total=len(ids))
    write_json(args.work_dir / "layers" / f"{reports[0]['rid']}.json", summary)
    return [{**info, **{k: v for k, v in row.items() if k != "per_layer"}} for row in summary.values()]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("ttft", "indexer", "capture"))
    p.add_argument("--model", choices=MODELS, required=True)
    p.add_argument("--input", type=Path, required=True, help="Local token file made by prepare.py")
    p.add_argument("--work-dir", required=True, type=Path, help="Same shared directory as launch.py")
    p.add_argument("--url", default="http://127.0.0.1:30000")
    p.add_argument("--chunk", type=int, choices=CHUNKS, default=16384)
    p.add_argument("--methods", nargs="+", choices=METHODS)
    p.add_argument("--lengths", type=int, nargs="+", help="One or more actual input lengths in tokens")
    p.add_argument("--target", type=int, choices=(6000, 12288), help="Fixed DoSA++ budget for ablations")
    args = p.parse_args()
    methods = args.methods or (["native"] if args.mode == "capture" else ["native", "dosapp"])
    if args.mode == "capture":
        if methods != ["native"]:
            p.error("Only native can produce captures")
        lengths = args.lengths or CONTEXTS
    elif args.mode == "indexer":
        if any(m not in ("native", "dosapp") for m in methods):
            p.error("Indexer profiling supports native and dosapp")
        lengths = args.lengths or [CONTEXTS[-1]]
        if len(lengths) != 1 or lengths[0] not in CONTEXTS:
            p.error("Choose one standard final length for the indexer sweep")
    else:
        lengths = args.lengths or (TTFT_CONTEXTS if args.chunk == 16384 else [TTFT_CONTEXTS[-1]])

    ids = json.loads(args.input.read_text())["input_ids"]
    if min(lengths) < 1 or max(lengths) > min(len(ids), CONTEXTS[-1]):
        p.error("Requested input length exceeds the available input or supported context")
    args.work_dir.mkdir(parents=True, exist_ok=True)
    path = args.work_dir / (args.mode + ".csv")
    for n in lengths:
        for method in methods:
            rows = measure(args, ids[:n], method)
            if rows:
                with path.open("a", newline="") as file:
                    writer = csv.DictWriter(file, fieldnames=list(rows[0]))
                    if not file.tell():
                        writer.writeheader()
                    writer.writerows(rows)
                print(rows[-1], flush=True)


if __name__ == "__main__":
    main()
