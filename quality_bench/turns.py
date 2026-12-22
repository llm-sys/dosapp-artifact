"""Replay the response start and quartiles of evaluator-collected native trajectories."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean

from .client import run


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, choices=("glm", "dots3"))
    p.add_argument("--work-dir", required=True, type=Path)
    p.add_argument("--url", default="http://127.0.0.1:30000")
    args = p.parse_args()
    directory = args.work_dir / "turns" / args.model
    with (directory / "recall.csv").open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(("model", "instance", "turn", "prompt", "method", "recall"))
        for path in sorted(directory.glob("*/*.json")):
            if path.parent.name.startswith("."):
                continue
            turn = json.loads(path.read_text())
            prompt, response = turn["input_ids"], turn["output_ids"]
            positions = sorted({len(prompt) - 1 + len(response) * i // 4 for i in range(4)})
            active = [p for p in positions if p >= 2048]
            if active:
                _, metrics = run(args.url, args.work_dir, prompt + response, "native", 1,
                                 recall=True, positions=active)
            for method in ("lisa", "dosapp"):
                recall = mean(1.0 if pos < 2048 else mean(v[method] for v in metrics[str(pos)].values())
                              for pos in positions)
                writer.writerow((args.model, path.parent.name, turn["turn"], len(prompt), method, recall))


if __name__ == "__main__":
    main()
