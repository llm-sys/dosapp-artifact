"""Single-request interface for task scoring and native-trajectory replay."""
import json
from pathlib import Path

import requests

from serving_bench.protocol import request_id, write_json


def run(url, work, tokens, method, max_tokens, *, target=12288, recall=False,
        allocations=False, global_count=None, return_ids=False, positions=None,
        question_position=None, paired=False, model=None):
    if len(tokens) <= 2048:
        method, global_count = 'native', None
    routed = global_count is not None or method in ("cache2", "cache4", "resmisa")
    arm = "native" if routed or recall else method
    rid = request_id("quality", arm, len(tokens), target=target if arm == "dosapp" else None)
    folder = Path(work) / "quality"
    control = folder / f"{rid}.json"
    if arm == "native":
        options = dict(method=method, recall=recall, allocations=allocations,
                       global_count=global_count, target=target, positions=positions,
                       question_position=question_position, paired=paired)
        write_json(control, options if routed or recall else {})
    response = requests.post(url.rstrip("/") + "/generate", json={
        "rid": rid, "input_ids": tokens, "stream": False,
        "sampling_params": {"temperature": 0, "max_new_tokens": max_tokens}
    }, timeout=7200)
    response.raise_for_status()
    result = response.json()
    meta = result["meta_info"]
    if meta["prompt_tokens"] != len(tokens) or (meta.get("finish_reason") or {}).get("type") == "abort":
        raise RuntimeError(f"Incomplete generation for {rid}")
    if len(tokens) > 2048:
        route = folder / f"{rid}.route.json"
        info = json.loads(route.read_text())
        if (model and info["model"] != model) or info["method"] != arm or (arm == "dosapp" and info["target"] != target):
            raise RuntimeError(f"Unexpected serving route for {rid}")
        route.unlink()
    if routed or recall:
        receipt = folder / f"{rid}.result.json"
        metrics = json.loads(receipt.read_text())
        receipt.unlink()
    else:
        metrics = {}
    if arm == "native":
        control.unlink()
    if return_ids:
        return result["text"], result["output_ids"]
    return result["text"], metrics


def generate(url, work, tokens, method, max_tokens, *, target=12288, recall=False, allocations=False, return_ids=False):
    output = run(url, work, tokens, method, max_tokens, target=target, recall=recall,
                 allocations=allocations, return_ids=return_ids)
    return output if return_ids else output[0]
