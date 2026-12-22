"""Install the benchmark hooks only in Python processes spawned by launch.py."""

import importlib.abc
import importlib.machinery
import os
import sys


class HookLoader(importlib.abc.Loader):
    def __init__(self, loader, hook):
        self.loader = loader
        self.hook = hook

    def create_module(self, spec):
        return self.loader.create_module(spec)

    def exec_module(self, module):
        self.loader.exec_module(module)
        import dosapp_worker

        getattr(dosapp_worker, self.hook)(module)

    def __getattr__(self, name):
        return getattr(self.loader, name)


class HookFinder(importlib.abc.MetaPathFinder):
    hooks = {
        "sglang.srt.model_executor.model_runner": "install_runner",
        "sglang.srt.layers.attention.dsa.dsa_indexer": "install_indexer",
        "sglang.srt.managers.scheduler": "install_scheduler",
    }

    def find_spec(self, fullname, path=None, target=None):
        if fullname in self.hooks:
            spec = importlib.machinery.PathFinder.find_spec(fullname, path)
            if spec is not None and spec.loader is not None:
                spec.loader = HookLoader(spec.loader, self.hooks[fullname])
                return spec
        return None


if os.getenv("DOSAPP_BENCH_DIR"):
    sys.meta_path.insert(0, HookFinder())
