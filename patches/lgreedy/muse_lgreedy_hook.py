"""[lgreedy] Hooks patches/lgreedy/muse_lgreedy.py into vLLM's GPU model runner (model runner v2). Loaded at
interpreter start by muse_lgreedy.pth (site-packages); stdlib only and a no-op unless MUSE_LOCAL_GREEDY=1. When
vllm.v1.worker.gpu.model_runner is imported, the module is executed unchanged and then muse_lgreedy.install(module)
wraps GPUModelRunner.sample (same one-shot meta-path pattern as patches/pov/muse_pov_hook.py)."""
import os
import sys

if os.environ.get("MUSE_LOCAL_GREEDY", "0") == "1":
    import importlib.abc
    import importlib.util

    _TARGET = "vllm.v1.worker.gpu.model_runner"

    class _MuseLGreedyFinder(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path, target=None):
            if name != _TARGET:
                return None
            sys.meta_path.remove(self)  # one-shot; the regular finders locate the module
            spec = importlib.util.find_spec(name)
            if spec is None or spec.loader is None:
                return spec
            exec_orig = spec.loader.exec_module

            def exec_module(module):
                exec_orig(module)
                import muse_lgreedy

                muse_lgreedy.install(module)

            spec.loader.exec_module = exec_module
            return spec

    sys.meta_path.insert(0, _MuseLGreedyFinder())
