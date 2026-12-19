"""[pov] Hooks patches/pov/muse_pov.py into vLLM's Muse Glimmer model module. Loaded at interpreter start by
muse_pov.pth (site-packages); stdlib only and a no-op unless MUSE_PREFILL_OVERLAP=1. When
vllm.model_executor.models.muse_glimmer is imported, the module is executed unchanged and then
muse_pov.install(module) wraps MuseGlimmerForCausalLM.forward."""
import os
import sys

if os.environ.get("MUSE_PREFILL_OVERLAP", "0") == "1":
    import importlib.abc
    import importlib.util

    _TARGET = "vllm.model_executor.models.muse_glimmer"

    class _MusePovFinder(importlib.abc.MetaPathFinder):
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
                import muse_pov

                muse_pov.install(module)

            spec.loader.exec_module = exec_module
            return spec

    sys.meta_path.insert(0, _MusePovFinder())
