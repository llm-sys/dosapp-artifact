"""Reduce fresh, local observations at the units used in Section 5."""
import csv
from collections import defaultdict
from statistics import fmean, geometric_mean, median

NAMES = {"glm": "GLM-5.2", "dots3": "dots3-note Preview", "ds": "DeepSeek-V3.2"}
METHOD = {"native": "Native DSA", "lisa": "LISA†", "hisa": "HiSA", "cache2": "IndexCache (G=2)",
          "cache4": "IndexCache (G=4)", "resmisa": "ResMiSA", "dosapp": "DoSA++"}
MILLION = 1 << 20


def records(root, pattern):
    for path in sorted(root.glob("**/" + pattern)):
        with path.open(newline="") as f:
            yield from csv.DictReader(f)


def write(folder, name, columns, rows):
    if not rows:
        return
    with (folder / (name + ".csv")).open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(columns.split())
        writer.writerows(rows)


def times(root, filename, metric):
    runs = defaultdict(list)
    for r in records(root, filename):
        n, b = int(r["context"]), int(r["target"])
        if n == MILLION - 7:
            n = MILLION
        runs[r["model"], int(r["chunk"]), n, r["method"], b].append(float(r[metric]))
    return {key: median(v) for key, v in runs.items()}


def latency(root, folder):
    ttft = times(root, "ttft.csv", "median_ms")
    indexer = times(root, "indexer.csv", "indexer_ms")
    for label, measured in (("ttft", ttft), ("indexer", indexer)):
        rows = []
        for (m, c, n, method, target), value in sorted(measured.items()):
            control = measured.get((m, c, n, "native", 0))
            rows.append((m, c, n, method, target, value, control / value if control else ""))
        write(folder, label + "_summary", "model chunk context method target ms speedup", rows)
    return {(m, c, n, method): v / 1000 for (m, c, n, method, b), v in ttft.items()
            if method != "dosapp" or b == (6000 if n == 32768 else 12288)}


def kernel(root, folder):
    cells = defaultdict(list)
    for file, method in (("indexer_folded.csv", "dosapp"), ("indexer_lisa.csv", "lisa")):
        for r in records(root, file):
            m, c, n = r["model"], int(r["chunk"]), int(r["context"])
            if method == "lisa":
                def time(arm):
                    return median(float(r[f"{arm}_{j}_ms"]) for j in range(1, 6))
                ratio = time("native") / time("lisa")
            else:
                if int(r["target"]) != (6000 if n == 32768 else 12288):
                    continue
                ratio = float(r["native_ms"]) / float(r["folded_ms"])
            cells[m, c, n, method].append(ratio)
    ratios = {key: median(v) for key, v in cells.items()}
    bars = {}
    for _, c, n, method in ratios:
        for heads, models in ((32, ["glm"]), (64, ["dots3", "ds"])):
            if all((m, c, n, method) in ratios for m in models):
                bars[heads, c, n, method] = geometric_mean(ratios[m, c, n, method] for m in models)
    write(folder, "kernel_pairs", "model chunk context method speedup", [(*k, v) for k, v in sorted(ratios.items())])
    write(folder, "figure5_bars", "heads chunk context method speedup", [(*k, v) for k, v in sorted(bars.items())])
    return bars


def quality_rows(root, suite):
    return records(root, f"quality/{suite}/*/*.csv")


def reduce_recall(root, folder, suite):
    # The client emits all layers for a prompt consecutively.
    from itertools import groupby
    scores = defaultdict(list)
    depth = defaultdict(list)
    def key(row):
        return row["model"], int(row["context"]), row["task"], row["sample"]
    for (model, n, task, sample), rows in groupby(quality_rows(root, suite), key):
        per_prompt = defaultdict(list)
        for row in rows:
            method = row["method"]
            overlap, mass = float(row["set"]), float(row["mass"])
            per_prompt[method].append((overlap, mass))
            if n == 524288 and model != "ds" and method in ("lisa", "dosapp"):
                depth[model, int(row["layer"]), method].append(overlap)
        for method, pairs in per_prompt.items():
            scores[model, n, method].append(tuple(map(fmean, zip(*pairs))))
    output = {k: tuple(100 * fmean(v) for v in zip(*values)) for k, values in scores.items()}
    means = [(*k, *v, len(scores[k])) for k, v in sorted(output.items())]
    for n, arm in sorted({(n, arm) for _, n, arm in output}):
        keys = [(m, n, arm) for m in NAMES]
        if all(k in output for k in keys):
            means.append(("model_mean", n, arm, *map(fmean, zip(*(output[k] for k in keys))),
                          sum(len(scores[k]) for k in keys)))
    write(folder, suite + "_means", "model context method set_pct mass_pct prompts", means)
    if depth:
        write(folder, "layer_comparison", "model layer method set_pct",
              [(*k, 100 * fmean(v)) for k, v in sorted(depth.items())])
    return output


def task_means(root, suite):
    tasks = defaultdict(list)
    for r in quality_rows(root, suite):
        tasks[r["model"], r["method"], int(r["context"]), r["task"]].append(float(r["score"]))
    series = defaultdict(list)
    for (m, method, n, _), values in tasks.items():
        series[m, method, n].append(fmean(values))
    return {k: 100 * fmean(v) for k, v in series.items()}


def quality(root, folder):
    tasks = defaultdict(list)
    ruler = task_means(root, "ruler")
    pairs = []
    for m in NAMES:
        lengths = sorted(n for model, arm, n in ruler if arm == "dosapp" and model == m)
        if not lengths:
            continue
        for n in lengths + [None]:
            ns = [n] if n else lengths
            native, ours = (fmean(ruler[m, arm, length] for length in ns) for arm in ("native", "dosapp"))
            pairs.append((m, n or "mean", native, ours, ours - native))
    for i in sorted({r[1] for r in pairs if r[1] != "mean"}):
        rows = [r for r in pairs if r[1] == i]
        if len(rows) == len(NAMES):
            pairs.append(("model_mean", i, *map(fmean, zip(*(r[2:] for r in rows)))))
    write(folder, "ruler_pairs", "model context native_pct dosapp_pct delta_pp", pairs)
    write(folder, "ruler_means", "model method context score_pct", [(*k, v) for k, v in sorted(ruler.items())])
    for (m, method, n), score in ruler.items():
        tasks["RULER", m, method].append(score)
    splits = defaultdict(list)
    for r in quality_rows(root, "longbench"):
        m, method, trial = r["model"], r["method"], int(r["repeat"])
        for group in ("all", r["task"]):
            splits[m, method, trial, group].append(float(r["score"]))
    for (m, method, trial, group), scores in splits.items():
        if group == "all":
            tasks["LongBench v2", m, method].append(100 * fmean(scores))
    write(folder, "longbench_runs", "model method repeat split accuracy_pct",
          [(*k, 100 * fmean(v)) for k, v in sorted(splits.items())])
    for r in records(root, "issues.csv"):
        tasks["SWE-bench Verified", r["model"], r["method"]].append(100 * int(r["resolved"]))
    turns = defaultdict(list)
    for r in records(root, "turns/*/recall.csv"):
        if int(r["prompt"]) > 65536:
            turns[r["model"], r["method"]].append(float(r["recall"]))
    write(folder, "swe_turns", "model method turns_over_64k recall_pct",
          [(*k, len(v), 100 * fmean(v)) for k, v in sorted(turns.items())])
    overall = defaultdict(dict)
    for (suite, m, method), v in tasks.items():
        overall[suite, m][method] = round(fmean(v), 2)
    table = []
    for (suite, model), values in overall.items():
        priors = set(values) - {"native", "dosapp"}
        if not priors or not {"native", "dosapp"}.issubset(values):
            continue
        winner = max(sorted(priors), key=values.get)
        native, prior, ours = (values[k] for k in ("native", winner, "dosapp"))
        table.append((suite, NAMES[model], METHOD[winner], native, prior, ours,
                      round(ours - native, 2), round(ours - prior, 2)))
    write(folder, "table1", "benchmark model best_prior native prior dosapp vs_native_pp vs_prior_pp", table)


def routing(root, folder):
    data = reduce_recall(root, folder, "allocation")
    columns = [("glm", MILLION), ("dots3", 524288), ("ds", 262144), ("ds", 524288), ("ds", MILLION)]
    rows = []
    for b in (6000, 12288):
        for g in (4, 3, 2, 1):
            values = [data.get((m, n, f"g{g}_{b}")) for m, n in columns]
            if any(values):
                rows.append((b, g, 4-g, *(round(v[0], 2) if v else "" for v in values)))
    write(folder, "table2", "target global local glm_1m dots3_512k ds_256k ds_512k ds_1m", rows)
    ablation = task_means(root, "ablation")
    write(folder, "ablation_scores", "model allocation context score_pct",
          [(*k, v) for k, v in sorted(ablation.items())])
