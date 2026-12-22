"""DoSA++ Q4 2:2 prefill indexer (H=32 and H=64).

Light symbols (config, SGLang hook) import eagerly; GPU-heavy symbols
(selector, TP8, builder) resolve lazily on first attribute access so that
importing the SGLang hook does not pull in Triton/DeepGEMM/FlashInfer.
"""

from __future__ import annotations

import importlib

from .config import DoSAPlusConfig
from .entry import flush_caches, prepare, reset_request, try_prefill

__all__ = [
    "DoSAPlusConfig",
    "DoSAPlusSelector",
    "clear_cache",
    "fast_native_prefix_select",
    "flush_caches",
    "load_modules",
    "prepare",
    "reset_request",
    "run_deferred_cleanup",
    "run_dosa_tp8",
    "shard_bounds",
    "try_prefill",
]

_LAZY = {
    "DoSAPlusSelector": ".selector",
    "clear_cache": ".selector",
    "fast_native_prefix_select": ".selector",
    "run_deferred_cleanup": ".selector",
    "run_dosa_tp8": ".tp8",
    "shard_bounds": ".tp8",
    "load_modules": ".build",
}


def __getattr__(name):
    module = _LAZY.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(module, __name__), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
