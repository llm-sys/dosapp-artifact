"""Extract the public HiSA prefill kernels without replacing the SGLang installation."""

import argparse
import shutil
import subprocess
import tempfile
from pathlib import Path

REMOTE = "https://github.com/xuyufei-a/sglang_hisa.git"
REVISION = "e399d9f33fecfe50b90fa65e3e0da01ea1572f8f"
SOURCE = "python/sglang/srt/layers/attention/nsa/hisa"
DEFAULT = Path.home() / ".cache" / "dosapp" / REVISION
FILES = (
    "__init__.py", "tilelang_kernels.py", "triton_kernels.py",
    "fast_topk_runtime.py", "hisa_topk_fused.py", "orchestrator.py",
    "csrc/fast_topk_runtime.cu", "csrc/hisa_topk_fused.cu",
)


def extract(checkout, destination):
    src = checkout / SOURCE
    dst = destination / "hisa_author"
    (dst / "csrc").mkdir(parents=True)
    for file in FILES:
        shutil.copyfile(src / file, dst / file)
    shutil.copyfile(checkout / "LICENSE", dst / "LICENSE")
    # Keep upstream's hierarchy and native operators. Resolve its four
    # sibling imports inside this isolated package instead of the server.
    orch = dst / "orchestrator.py"
    orch.write_text(orch.read_text().replace("from sglang.srt.layers.attention.nsa.hisa.", "from ."))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, default=DEFAULT)
    args = parser.parse_args()
    args.dest.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.dest) as tmp:
        checkout = Path(tmp)
        for command in (
            ["init", "-q"],
            ["remote", "add", "origin", REMOTE],
            ["fetch", "-q", "--depth=1", "--filter=blob:none", "origin", REVISION],
            ["checkout", "-q", "FETCH_HEAD", "--", SOURCE, "LICENSE"],
        ):
            subprocess.run(["git", *command], cwd=checkout, check=True)
        extract(checkout, args.dest)
    print(f"HiSA {REVISION} installed under {args.dest}")


if __name__ == "__main__":
    main()
