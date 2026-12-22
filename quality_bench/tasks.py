"""Inputs and answer metrics. All records are created on the evaluator's machine."""
import json
import re
import string
import subprocess
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

TASKS = ("niah_single_1", "niah_single_2", "niah_single_3", "niah_multikey_1",
         "niah_multikey_2", "niah_multikey_3", "niah_multivalue", "niah_multiquery",
         "vt", "cwe", "fwe", "qa_1", "qa_2")
LIMITS = {"vt": 30, "cwe": 120, "fwe": 50, "qa_1": 32, "qa_2": 32}
ALIASES = dict(zip(("ruler_niah_s_1", "ruler_niah_s_2", "ruler_niah_s_3",
                    "ruler_niah_mk_1", "ruler_niah_mk_2", "ruler_niah_mk_3",
                    "ruler_niah_mv", "ruler_niah_mq", "ruler_vt", "ruler_cwe",
                    "ruler_fwe", "ruler_qa_1", "ruler_qa_2"), TASKS))


@dataclass
class Example:
    task: str
    sample: str
    ids: list[int]
    gold: list[str] | str
    limit: int
    question_position: int | None = None
    answer_stem: str = ""


def prepare(source, tokenizer, folder, length):
    scripts = Path(source).resolve() / "scripts"
    # The generator reserves the answer budget. Leave room for chat delimiters too.
    length -= 128
    for task in TASKS:
        subprocess.run([sys.executable, "data/prepare.py", "--save_dir", str(folder.resolve()),
                        "--task", task, "--tokenizer_type", "hf", "--tokenizer_path", str(tokenizer),
                        "--max_seq_length", str(length), "--num_samples", "100"], cwd=scripts, check=True)


def chat_input(tokenizer, task, user, stem):
    """Locate the first question word in the final, chat-formatted token sequence."""
    if task.startswith("niah"):
        start = max(user.rfind("\nWhat is the special magic"), user.rfind("\nWhat are all the special magic"))
        marker = "\n"
    else:
        marker = "\nQuestion: "
        start = user.rfind(marker)
    if start < 0:
        raise ValueError(f"Missing final question in {task}")
    question = user[start + len(marker):].lstrip()
    # The assistant continues from the supplied stem, without a terminating EOS.
    messages = [{"role": "user", "content": user}, {"role": "assistant", "content": stem}]
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, continue_final_message=True)
    if not prompt.endswith(stem):
        # Some templates trim the stem or append an end-of-message token.
        prompt = tokenizer.apply_chat_template(messages[:1], tokenize=False, add_generation_prompt=True) + stem
    offset = prompt.rfind(question.rstrip(), 0, len(prompt) - len(stem))
    if offset < 0:
        raise ValueError(f"Chat template changed the question in {task}")
    if getattr(tokenizer, "is_fast", False):
        enc = tokenizer(prompt, add_special_tokens=False, return_offsets_mapping=True)
        pos = enc.char_to_token(offset)
        if pos is not None:
            return enc.input_ids, pos
    ids = tokenizer.encode(prompt, add_special_tokens=False)
    decoded = tokenizer.decode(ids, skip_special_tokens=False)
    offset = decoded.rfind(question.rstrip())
    if offset < 0:
        raise ValueError("Cannot map question to token IDs. Supply --ruler-inputs with exact positions.")
    lo, hi = 0, len(ids)
    while lo < hi:
        mid = (lo + hi) // 2
        if len(tokenizer.decode(ids[:mid + 1], skip_special_tokens=False)) > offset:
            hi = mid
        else:
            lo = mid + 1
    return ids, lo


def generated(folder, tokenizer, count):
    for task in TASKS:
        with (folder / task / "validation.jsonl").open() as file:
            for i, line in enumerate(file):
                if i >= count:
                    break
                row = json.loads(line)
                stem = row["answer_prefix"]
                ids, pos = chat_input(tokenizer, task, row["input"], stem)
                yield Example(task, str(row["index"]), ids, row["outputs"], LIMITS.get(task, 128), pos, stem)


def supplied(path):
    """Read evaluator-owned chat IDs verbatim, with zero-based question positions."""
    with path.open() as file:
        for line in file:
            row = json.loads(line)
            task = ALIASES.get(row["task"], row["task"])
            sample = row["sample_id"]
            ids = row["input_ids"]
            yield Example(task, str(sample), ids, row["gold"],
                          row.get("max_new_tokens", row.get("max_tokens", LIMITS.get(task, 128))),
                          row["question_position"], row["answer_stem"])


def ruler(folder, tokenizer, ablation, inputs=None):
    count = 20 if ablation else 100
    seen = defaultdict(set)
    rows = supplied(inputs) if inputs else generated(folder, tokenizer, count)
    for row in rows:
        if row.task not in TASKS or row.sample in seen[row.task]:
            raise ValueError(f"Unknown task or duplicate example {row.task}/{row.sample}")
        if ablation and len(seen[row.task]) >= count:
            continue
        seen[row.task].add(row.sample)
        yield row
    if any(len(seen[t]) != count for t in TASKS):
        raise ValueError(f"Expected {count} unique samples for each of the 13 RULER tasks")


def longbench(tokenizer, prompt_file, model):
    from datasets import load_dataset
    template = Path(prompt_file).read_text()
    for row in load_dataset("THUDM/LongBench-v2", split="train"):
        prompt = template.replace("$DOC$", row["context"].strip()).replace("$Q$", row["question"].strip())
        for label in "ABCD":
            prompt = prompt.replace(f"$C_{label}$", row[f"choice_{label}"].strip())
        ids = tokenizer.apply_chat_template([{"role": "user", "content": prompt}],
                                            tokenize=True, add_generation_prompt=True)
        if hasattr(ids, "input_ids"):
            ids = ids.input_ids
        if model == "dots3" and len(ids) > 522000:
            ids = ids[:261000] + ids[-261000:]
        yield Example(row["length"], row["_id"], ids, row["answer"], 2048 if model == "dots3" else 128)


def normalize(text):
    text = text.lower().translate(str.maketrans("", "", string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", text).split())


def score(suite, task, text, references, answer_stem=""):
    if suite == "longbench":
        text = text.replace("*", "")
        match = re.search(r"The correct answer is \(([A-D])\)", text) or re.search(r"The correct answer is ([A-D])", text)
        return float(bool(match) and match[1] == references)
    text = answer_stem + text
    if isinstance(references, str):
        references = [references]
    if task.startswith("qa_"):
        # HELMET accepts either the full prediction or its first parsed answer line.
        if isinstance(references[0], list):
            references = [item for group in references for item in group]
        match = re.search(r"Answer:(.*)", text, re.I) or re.match(r"(.*)", text)
        parsed = re.sub(r"^Answer:", "", match[1].strip(), flags=re.I).strip()
        answers = (normalize(text), normalize(parsed))
        return float(any(normalize(ref) in answer for ref in references for answer in answers))
    return sum(ref.lower() in text.lower() for ref in references) / len(references)
