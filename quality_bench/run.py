"""Collect Figure 6, Table 1 and Table 2 observations from a live server."""
import argparse
import csv
import os
from pathlib import Path

from .client import run
from .tasks import longbench, prepare, ruler, score

LENGTHS = (32768, 65536, 131072, 262144, 524288, 1048576)
ABLATION = {"ds": LENGTHS[-3:], "glm": LENGTHS[-3:], "dots3": LENGTHS[-3:-1]}


def methods(model):
    names = ["native", "lisa", "hisa", "resmisa", "dosapp"]
    if model != "glm":
        names.append("cache2")
    if model == "ds":
        names.append("cache4")
    return names


def collect(args, length, examples, destination):
    model, suite = args.model, args.suite
    target = 6000 if length == 32768 else 12288
    repeats = 5 if suite == "longbench" and model == "dots3" else 1
    fields = ("model", "context", "task", "sample", "repeat", "method", "layer", "set", "mass", "score",
              "input_tokens", "question_position")
    # Keep interrupted measurements out of the report's CSV search.
    pending = destination.with_suffix(".part")
    with pending.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(fields)
        for item in examples:
            base = (model, length, item.task, item.sample)
            positions = (len(item.ids), item.question_position)
            call = (args.url, args.work_dir, item.ids)

            def write_score(method, trial, answer):
                value = score(suite, item.task, answer, item.gold, item.answer_stem)
                writer.writerow((*base, trial, method, "", "", "", value, *positions))

            if suite in ("recall", "allocation"):
                _, layers = run(*call, "native", 1, target=target, model=model,
                                question_position=item.question_position,
                                recall=True, paired=args.paired, allocations=suite == "allocation")
                for layer, metrics in layers.items():
                    for method, (overlap, mass) in metrics.items():
                        if (suite == "allocation") == method.startswith("g"):
                            writer.writerow((*base, 0, method, layer, overlap, mass, "", *positions))
            elif suite == "ablation":
                for budget in (6000, 12288):
                    for g in (4, 3, 2, 1):
                        answer, _ = run(*call, "dosapp", item.limit, model=model, target=budget, global_count=g)
                        write_score(f"g{g}_{budget}", 0, answer)
            else:
                for trial in range(repeats):
                    for method in (("native", "dosapp") if args.paired else methods(model)):
                        answer, _ = run(*call, method, item.limit, model=model, target=target)
                        write_score(method, trial, answer)
            file.flush()
    pending.replace(destination)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("suite", choices=["recall", "ruler", "longbench", "allocation", "ablation"])
    p.add_argument("--paired", action="store_true", help="Compare just native DSA and DoSA++")
    p.add_argument("--work-dir", type=Path, required=True)
    p.add_argument("--model", choices=ABLATION, required=True)
    p.add_argument("--tokenizer", type=Path)
    p.add_argument("--url", default="http://127.0.0.1:30000")
    p.add_argument("--lengths", type=int, nargs="+", choices=LENGTHS)
    p.add_argument("--ruler", type=Path, default=os.getenv("RULER"), help="RULER checkout for generation")
    p.add_argument("--ruler-inputs", type=Path,
                   help="Read local chat inputs from DIR/<model>/<length>.jsonl instead of generating prompts")
    p.add_argument("--prompt", type=Path, default=os.getenv("LONGBENCH_PROMPT"))
    p.add_argument("--trust-remote-code", action="store_true")
    args = p.parse_args()
    if args.suite == "longbench" and (args.model == "ds" or not args.prompt or args.ruler_inputs):
        p.error("LongBench v2 requires glm or dots3 and the official --prompt file")
    tokenizer = None
    if not args.ruler_inputs:
        if not args.tokenizer:
            p.error("Supply --tokenizer to render chat inputs.")
        from transformers import AutoTokenizer
        path = args.tokenizer.resolve()
        tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=args.trust_remote_code)
    folder = args.work_dir / "quality" / args.suite / args.model
    folder.mkdir(parents=True, exist_ok=True)
    subset = args.suite in ("allocation", "ablation")
    lengths = ABLATION[args.model] if subset else LENGTHS[:5 if args.model == "dots3" else 6]
    if args.suite == "longbench":
        collect(args, 0, longbench(tokenizer, args.prompt, args.model), folder / "scores.csv")
        return
    for n in args.lengths or lengths:
        data = args.work_dir / "ruler" / args.model / str(n)
        inputs = args.ruler_inputs / args.model / f"{n}.jsonl" if args.ruler_inputs else None
        if args.ruler and not inputs:
            prepare(args.ruler, path, data, n)
        collect(args, n, ruler(data, tokenizer, subset, inputs), folder / f"{n}.csv")


if __name__ == "__main__":
    main()
