"""Build DoSA++ CUDA extensions from this checkout.

Optional prebuild::

    python -m sglang.srt.layers.attention.dsa.dosa_plus.build
    python -m sglang.srt.layers.attention.dsa.dosa_plus.build --heads 32

Every CUDA source is compiled from ``python/sglang/kernels/jit/csrc/attention``
relative to this file, with no research-directory or prebuilt-binary dependency.
Include paths for DeepGEMM and FlashInfer/CUTLASS are resolved from the installed
packages at build time.

Roles (eight extensions when both head counts are requested):

===============  =================================================  =============
role             source                                              extra flags
===============  =================================================  =============
upstream         dosa_plus_upstream/upstream.cu                      -
upstream_nofmad  dosa_plus_upstream/upstream_nofmad.cu                -fmad=false
scan             dosa_plus_scan/scan_v7.cu                           13 -D macros
compact          dosa_plus_scan/compact_v5.cu                        -
finish_h32       dosa_plus_finish/finish.cu                          -DDOSA_INDEX_HEADS=32
recovery_h32     dosa_plus_finish/recovery.cu                        -DDOSA_INDEX_HEADS=32
finish_h64       dosa_plus_finish/finish.cu                          -DDOSA_INDEX_HEADS=64
recovery_h64     dosa_plus_finish/recovery.cu                        -DDOSA_INDEX_HEADS=64
===============  =================================================  =============

Artifacts are cached under ``TORCH_EXTENSIONS_DIR`` (or PyTorch's default build
root) keyed by the source-tree hash, compile flags, toolchain identity and the
hash of this builder. A ``complete.json`` receipt written atomically records that
identity; a binary whose receipt does not match is rebuilt.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import importlib.util
import json
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

__all__ = [
    "SCAN_MACROS",
    "cache_identity",
    "load_modules",
    "prebuild",
    "source_tree",
]

# Exact validated scan_v7a_x32 configuration (build_v4_scan_x32/BUILD.json).
SCAN_MACROS = (
    "-DV5_CONSUMERS=2",
    "-DV5_WARP_BARRIER=1",
    "-DV5_PROD_META=1",
    "-DV5_SAT_PAIRS=8",
    "-DDSA_COUNT=1",
    "-DV5_COUNT_ONLY=0",
    "-DV6_ALT_WG=0",
    "-DV6_MAGIC_PRMT=1",
    "-DV7_OWNER_STORE=0",
    "-DV7_META_PREPASS=1",
    "-DV7_EVICT_FIRST=0",
    "-DV7_TMEM_X32=1",
    "-DV7_SAT_X2=0",
)

BASE_CFLAGS = ("-O3", "-std=c++20", "-fvisibility=hidden", "-fno-gnu-unique")
BASE_CUDA_FLAGS = (
    "-O3",
    "-std=c++20",
    "--ftz=false",
    "-lineinfo",
    "--expt-relaxed-constexpr",
    "--expt-extended-lambda",
    "-gencode=arch=compute_100a,code=sm_100a",
    "-Xcompiler=-fvisibility=hidden",
    "-Xcompiler=-fno-gnu-unique",
)
NOFMAD_FLAGS = ("-fmad=false",)
INDEX_HEADS = 32, 64


def source_tree() -> Path:
    """``python/sglang/kernels/jit/csrc/attention`` for this checkout."""
    return Path(__file__).resolve().parents[5] / "kernels/jit/csrc/attention"


def _source_roles(heads):
    tree = source_tree()
    upstream, scan, finish = tree / "dosa_plus_upstream", tree / "dosa_plus_scan", tree / "dosa_plus_finish"
    roles = {
        "upstream": (upstream / "upstream.cu", ()),
        "upstream_nofmad": (upstream / "upstream_nofmad.cu", NOFMAD_FLAGS),
        "scan": (scan / "scan_v7.cu", SCAN_MACROS),
        "compact": (scan / "compact_v5.cu", ()),
    }
    for h in heads:
        roles[f"finish_h{h}"] = (finish / "finish.cu", (f"-DDOSA_INDEX_HEADS={h}",))
        roles[f"recovery_h{h}"] = (finish / "recovery.cu", (f"-DDOSA_INDEX_HEADS={h}",))
    return roles


def _package_include_dirs():
    """Resolve DeepGEMM and FlashInfer/CUTLASS include roots from the environment."""
    wanted = (
        ("deep_gemm", "include", True),
        ("flashinfer", "data/cutlass/include", True),
        ("flashinfer", "data/cutlass/tools/util/include", True),
    )
    includes = []
    for package, suffix, required in wanted:
        spec = importlib.util.find_spec(package)
        if spec is None or spec.origin is None:
            if required:
                raise RuntimeError(f"DoSA++ requires an installed {package} package")
            continue
        path = Path(spec.origin).parent / suffix
        if not path.is_dir():
            raise RuntimeError(f"DoSA++ requires {package} headers at {path}")
        includes.append(str(path))
    return includes


def _tree_digest(root: Path) -> str:
    digest = hashlib.sha256()
    files = sorted(p for p in root.rglob("*") if p.suffix in (".cu", ".cuh", ".inl"))
    for file in files:
        digest.update(str(file.relative_to(root)).encode())
        digest.update(b"\0")
        digest.update(file.read_bytes())
    return digest.hexdigest()


def _builder_digest() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


@lru_cache(maxsize=32)
def _identity_cached(role, source, flags, tree, builder):
    import torch
    from torch.utils.cpp_extension import CUDA_HOME

    if CUDA_HOME is None:
        raise RuntimeError("DoSA++ requires a CUDA 12.8+ toolchain")
    versions = {}
    for package in ("deep-gemm", "flashinfer-python"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    nvcc = Path(CUDA_HOME) / "bin/nvcc"
    stat = nvcc.stat()
    return {
        "module": role,
        "source": str(source),
        "source_tree_sha256": tree,
        "compile_flags": list(flags),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "python": sys.implementation.cache_tag,
        "deep_gemm": versions["deep-gemm"],
        "flashinfer": versions["flashinfer-python"],
        "nvcc": [str(nvcc.resolve()), stat.st_size, stat.st_mtime_ns],
        "cxx": os.environ.get("CXX", "c++"),
        "builder_sha256": builder,
    }


def cache_identity(role: str, source: Path, flags=()) -> dict:
    """Reproducible cache key for one extension role."""
    source, flags = Path(source), tuple(flags)
    return _identity_cached(role, str(source), flags, _tree_digest(source.parent), _builder_digest())


def _build_dir(role, source, flags):
    from torch.utils.cpp_extension import get_default_build_root

    flags_tag = hashlib.sha256("\0".join(flags).encode()).hexdigest()[:8]
    name = f"dosa_plus_{role}_{_tree_digest(source.parent)[:12]}_{flags_tag}_sm100"
    root = Path(os.environ.get("TORCH_EXTENSIONS_DIR", get_default_build_root()))
    directory = root / name
    directory.mkdir(parents=True, exist_ok=True)
    return name, directory


def _load(role, source, flags, verbose):
    from torch.utils.cpp_extension import CUDA_HOME, load

    source = Path(source)
    if not source.is_file():
        raise FileNotFoundError(f"DoSA++ {role}: missing CUDA source {source}")
    flags = tuple(flags)
    name, directory = _build_dir(role, source, flags)
    binary, receipt = directory / (name + ".so"), directory / "complete.json"
    identity = cache_identity(role, source, flags)
    if binary.is_file() and receipt.is_file():
        try:
            if json.loads(receipt.read_text()) == identity:
                spec = importlib.util.spec_from_file_location(name, binary)
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
                return module
        except (OSError, json.JSONDecodeError):
            pass  # Corrupt or half-written receipt: rebuild below.
    includes = _package_include_dirs()
    includes.extend(str(p) for p in (source.parent, source_tree()))
    module = load(
        name=name,
        sources=[str(source)],
        build_directory=str(directory),
        extra_include_paths=includes,
        extra_cflags=list(BASE_CFLAGS),
        extra_cuda_cflags=list(BASE_CUDA_FLAGS) + list(flags),
        extra_ldflags=[f"-L{CUDA_HOME}/lib64/stubs", "-lcuda"],
        verbose=verbose,
    )
    temporary = receipt.with_suffix(f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(identity))
    temporary.replace(receipt)
    return module


def _resolve_heads(heads):
    if heads is None:
        return INDEX_HEADS
    if isinstance(heads, int):
        heads = (heads,)
    resolved = tuple(sorted({int(h) for h in heads}))
    unknown = [h for h in resolved if h not in INDEX_HEADS]
    if unknown:
        raise ValueError(f"DoSAPlus supports heads in {INDEX_HEADS}, got {unknown}")
    if not resolved:
        raise ValueError("DoSAPlus needs at least one head count")
    return resolved


# In-process module cache: role -> loaded extension. Populated once under
# ``_MODULE_LOCK``; repeated ``load_modules`` calls never re-hash sources or
# re-run ``exec_module``.
_MODULE_CACHE: dict = {}
_MODULE_LOCK = threading.Lock()


def load_modules(heads=None, verbose=False):
    """Load shared and head-specific extensions, building missing ones in parallel.

    ``heads=None`` loads both H=32 and H=64; pass ``32`` or ``64`` to load only
    one head's ``finish``/``recovery`` pair. Results are memoised in-process.
    """
    resolved = _resolve_heads(heads)
    wanted = _role_names(resolved)
    cached = _cached_roles(wanted)
    if cached is not None:
        return cached
    with _MODULE_LOCK:
        cached = _cached_roles(wanted)
        if cached is not None:
            return cached
        roles = {role: spec for role, spec in _source_roles(resolved).items() if role not in _MODULE_CACHE}
        if roles:
            with ThreadPoolExecutor(max_workers=min(8, len(roles))) as executor:
                futures = {
                    role: executor.submit(_load, role, source, flags, verbose)
                    for role, (source, flags) in roles.items()
                }
                loaded = {role: future.result() for role, future in futures.items()}
            _MODULE_CACHE.update(loaded)
        return {role: _MODULE_CACHE[role] for role in wanted}


def _role_names(heads):
    names = ["upstream", "upstream_nofmad", "scan", "compact"]
    for h in heads:
        names += [f"finish_h{h}", f"recovery_h{h}"]
    return tuple(names)


def _cached_roles(wanted):
    """Lock-free fast path: dict reads are atomic under the GIL and entries are never removed."""
    try:
        return {role: _MODULE_CACHE[role] for role in wanted}
    except KeyError:
        return None


def prebuild(heads=None, verbose=True):
    """Compile every requested role and print the resolved binary paths."""
    for role, module in load_modules(heads=heads, verbose=verbose).items():
        print(f"{role}: {module.__file__}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Prebuild the DoSA++ extensions")
    parser.add_argument("--heads", type=int, nargs="+", default=None, choices=INDEX_HEADS,
                        help="head counts to prebuild (default: 32 and 64)")
    parser.add_argument("--quiet", action="store_true", help="suppress per-role compile output")
    args = parser.parse_args()
    prebuild(heads=args.heads, verbose=not args.quiet)
