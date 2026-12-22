"""Wire format and reductions shared by the benchmark client and workers."""

import json
import re
import statistics
import uuid
from dataclasses import dataclass
from pathlib import Path

CHUNKS = (4096, 8192, 16384, 32768)
CONTEXTS = (32768, 65536, 131072, 262144, 524288, 786432, 1048576)
TTFT_CONTEXTS = CONTEXTS[:-1] + (1048569,)
METHODS = ("native", "dosapp", "lisa", "hisa")
# (heads, producing layer count, last producing layer)
MODELS = {"glm": (32, 21, 74), "dots3": (64, 13, 45), "ds": (64, 61, 60)}
_REQUEST = re.compile(
    r"dpp-(warm|ttft|quality|indexer|capture)-(native|dosapp|lisa|hisa)-"
    r"([1-9][0-9]*)-(0|6000|12288)-([0-9a-f]{32})"
)


@dataclass(frozen=True)
class Request:
    rid: str
    mode: str
    method: str
    total: int
    target: int

    @property
    def variant(self):
        if self.method == "dosapp":
            return "ttft" if self.total <= 32768 else "original"
        return {"native": "stock", "lisa": "threshold", "hisa": "hisa"}[self.method]


def parse_request(rid):
    match = _REQUEST.fullmatch(rid)
    if not match:
        raise ValueError("Invalid benchmark request ID")
    mode, method, total, target, _ = match.groups()
    if (method == "dosapp") != (target != "0"):
        raise ValueError("Only dosapp takes a proposal budget")
    if mode == "capture" and method != "native":
        raise ValueError("Captures require the native selector")
    if mode == "indexer" and method not in ("native", "dosapp"):
        raise ValueError("The in-service indexer comparison supports native and dosapp")
    return Request(rid, mode, method, int(total), int(target))


def request_id(mode, method, tokens, *, target=None):
    """Create a unique SGLang rid. Pass the actual prefill length, excluding generation."""
    if target is None:
        target = (6000 if tokens <= 32768 else 12288) if method == "dosapp" else 0
    rid = f"dpp-{mode}-{method}-{tokens}-{target}-{uuid.uuid4().hex}"
    return parse_request(rid).rid


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def aggregate_indexer(reports, *, model, chunk, total):
    """Take the maximum rank per repetition, median per layer, then mean over layers."""
    if len(reports) != 8 or {r["rank"] for r in reports} != set(range(8)):
        raise ValueError("Expected one indexer result from each of eight ranks")
    summaries = {}
    for n in CONTEXTS:
        if n > total:
            break
        cells = [r["targets"][str(n)] for r in reports]
        layers = sorted(cells[0], key=int)
        if len(layers) != MODELS[model][1] or any(set(c) != set(layers) for c in cells):
            raise ValueError(f"Incomplete or inconsistent layer coverage at {n}")
        result = {}
        for lid in layers:
            row = {}
            for metric in ("indexer", "selector"):
                samples = [c[lid][metric] for c in cells]
                if any(len(s) != 4 for s in samples):
                    raise ValueError(f"Expected one warmup and three repetitions at {n}, layer {lid}")
                slowest = [max(values) for values in zip(*samples)]
                row[metric + "_ms"] = statistics.median(slowest[1:])
                row[metric + "_max_rank_ms"] = slowest
            result[lid] = row
        summaries[n] = {
            "context": n, "chunk": chunk, "layers": len(layers), "per_layer": result,
            **{k: statistics.mean(r[k] for r in result.values()) for k in ("indexer_ms", "selector_ms")},
        }
    return summaries
