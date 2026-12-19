"""[hostpf] Hooks patches/hostar2/muse_hostpf.py into vLLM's Muse Glimmer and DFlash model modules. Loaded at
interpreter start by muse_hostpf.pth (site-packages); stdlib only and a no-op unless MUSE_HOSTPF=1. When one of the
modules below is imported it is executed unchanged and then the matching muse_hostpf.install_* wraps the model
class's forward (same one-shot meta-path pattern as patches/pov/muse_pov_hook.py; composes with it)."""
import os
import sys

if os.environ.get("MUSE_HOSTPF", "0") == "1":
    import importlib.abc
    import importlib.util

    _TARGETS = {
        "vllm.model_executor.models.muse_glimmer": "install_target",
        "vllm.model_executor.models.qwen3_dflash": "install_drafter",
    }

    class _MuseHostpfFinder(importlib.abc.MetaPathFinder):
        def __init__(self, name, fn):
            self.name, self.fn = name, fn

        def find_spec(self, name, path, target=None):
            if name != self.name:
                return None
            sys.meta_path.remove(self)  # one-shot; the regular finders locate the module
            spec = importlib.util.find_spec(name)
            if spec is None or spec.loader is None:
                return spec
            exec_orig = spec.loader.exec_module
            fn = self.fn

            def exec_module(module):
                exec_orig(module)
                import muse_hostpf

                getattr(muse_hostpf, fn)(module)

            spec.loader.exec_module = exec_module
            return spec

    for _n, _f in _TARGETS.items():
        sys.meta_path.insert(0, _MuseHostpfFinder(_n, _f))
