"""Tokenize a user-supplied UTF-8 source with the tokenizer of the evaluated checkpoint."""

import argparse
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tokenizer", required=True, help="Local tokenizer directory")
    p.add_argument("--text", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--tokens", type=int, default=1048576)
    p.add_argument("--repeat", action="store_true", help="Repeat a short token stream to fill the length")
    p.add_argument("--trust-remote-code", action="store_true")
    args = p.parse_args()
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        args.tokenizer, local_files_only=True, trust_remote_code=args.trust_remote_code
    )
    ids = tokenizer.encode(args.text.read_text(encoding="utf-8"), add_special_tokens=False)
    if not ids or args.tokens < 1:
        p.error("A nonempty source and a positive token count are required")
    if len(ids) < args.tokens and not args.repeat:
        p.error(f"Only {len(ids)} tokens. Supply more text or explicitly choose --repeat")
    repeats = (args.tokens + len(ids) - 1) // len(ids)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as out:
        json.dump({"input_ids": (ids * repeats)[:args.tokens]}, out, separators=(",", ":"))
    print(f"Wrote {args.tokens} tokens from {len(ids)} source tokens")


if __name__ == "__main__":
    main()
