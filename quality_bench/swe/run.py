"""Collect and evaluate one method on the SWE-bench Verified test split."""

import argparse
import csv
import json
import os
import subprocess
import sys
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATASET = "SWE-bench/SWE-bench_Verified"
ISSUES = 500


def collect(args, tag):
    config = dict(endpoint=args.endpoint, work=str(args.work_dir.resolve()),
                  tokenizer=str(args.tokenizer.resolve()), trust_remote_code=args.trust_remote_code,
                  method=args.method, max_tokens=args.max_new_tokens,
                  model=args.model, record_turns=args.record_turns)
    cmd = [
        sys.executable, "-m", "minisweagent.run.benchmarks.swebench",
        "--subset", DATASET, "--split", "test", "--output", str(args.out), "--workers", "1",
        "--model", tag, "--model-class", "quality_bench.swe.adapter.SGLangModel",
        "--config", "swebench_backticks.yaml",
    ]
    env = dict(os.environ, DOSAPP_SWE_CONFIG=json.dumps(config))
    subprocess.run(cmd, cwd=ROOT, env=env, check=True)


def publish_turns(folder, issue, info):
    session = info.get("turn_session")
    if not session:
        raise RuntimeError(f"No native turns recorded for {issue}. Use a fresh collection directory.")
    pending = folder / (".pending-" + session)
    final = folder / issue
    if pending.exists():
        if final.exists():
            raise FileExistsError(f"Refusing to replace an earlier trajectory in {final}")
        pending.rename(final)
    total = info["model_stats"]["api_calls"]
    if not total or sorted(p.name for p in final.glob("*.json")) != [
            f"{i:06d}.json" for i in range(1, total + 1)]:
        raise RuntimeError(f"Incomplete turn records for {issue}.")


def predictions(folder, tag, turns=None):
    predictions = json.loads((folder / "preds.json").read_text())
    if len(predictions) != ISSUES:
        raise ValueError(f"Expected {ISSUES} predictions, found {len(predictions)}")
    failures = []
    for issue, record in predictions.items():
        if record["model_name_or_path"] != tag or record["instance_id"] != issue:
            raise ValueError(f"Unexpected prediction for {issue}. Use a separate output per method.")
        trajectory = folder / issue / f"{issue}.traj.json"
        info = json.loads(trajectory.read_text())["info"] if trajectory.exists() else None
        if not info or info.get("traceback"):
            failures.append(issue)
        elif turns is not None:
            publish_turns(turns, issue, info)
    if failures:
        raise RuntimeError(f"Agent or environment errors in {len(failures)} trajectories: {failures}")
    return set(predictions)


def evaluate(args, tag):
    run_id = "verified-" + uuid.uuid4().hex[:12]
    subprocess.run([
        sys.executable, "-m", "swebench.harness.run_evaluation",
        "--dataset_name", DATASET, "--split", "test", "--predictions_path", "preds.json",
        "--run_id", run_id, "--max_workers", str(args.eval_workers),
    ], cwd=args.out, check=True)
    return args.out / f"{tag}.{run_id}.json"


def export(report, expected, model, method, path):
    result = json.loads(report.read_text())
    solved = set(result["resolved_ids"])
    unsolved = set(result["unresolved_ids"])
    empty = set(result["empty_patch_ids"])
    if (result["total_instances"] != ISSUES or result["error_ids"] or result["incomplete_ids"]
            or set(result["submitted_ids"]) != expected or solved | unsolved | empty != expected
            or len(solved) + len(unsolved) + len(empty) != ISSUES):
        raise RuntimeError(f"Incomplete evaluation. Inspect {report} and the harness logs.")
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["model", "method", "instance_id", "resolved"])
        for issue in sorted(expected):
            writer.writerow([model, method, issue, int(issue in solved)])
    print(f"{model} {method} resolved {len(solved)}/{ISSUES}. Wrote {path}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, choices=["glm", "dots3"])
    p.add_argument("--method", required=True,
                   choices=["native", "dosapp", "lisa", "hisa", "resmisa", "cache2"])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--stage", choices=["collect", "evaluate", "all"], default="all")
    p.add_argument("--endpoint", "--url", default="http://127.0.0.1:30000")
    p.add_argument("--work-dir", type=Path, help="Shared work directory of the quality server")
    p.add_argument("--tokenizer", type=Path, help="Local tokenizer for the served checkpoint")
    p.add_argument("--trust-remote-code", action="store_true")
    p.add_argument("--record-turns", action="store_true",
                   help="Keep native input and output token IDs per turn for recall replay")
    p.add_argument("--max-new-tokens", type=int, default=4096)
    p.add_argument("--eval-workers", type=int, default=1)
    args = p.parse_args()
    if args.method == "cache2" and args.model != "dots3":
        p.error("The two-layer IndexCache run applies to dots3 only.")
    if args.record_turns and (args.method != "native" or args.stage == "evaluate"):
        p.error("--record-turns requires a native collection run.")
    if args.stage != "evaluate" and (not args.tokenizer or not args.work_dir):
        p.error("Collection needs --tokenizer and --work-dir.")
    if min(args.max_new_tokens, args.eval_workers) < 1:
        p.error("Token and worker counts must be positive.")
    args.out = args.out.resolve()
    tag = f"{args.model}-{args.method}"
    if args.stage != "evaluate":
        collect(args, tag)
    turns = args.work_dir / "turns" / args.model if args.record_turns else None
    expected = predictions(args.out, tag, turns)
    if args.stage != "collect":
        report = evaluate(args, tag)
        export(report, expected, args.model, args.method, args.out / "issues.csv")


if __name__ == "__main__":
    main()
