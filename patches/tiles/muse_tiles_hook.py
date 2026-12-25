"""[tiles] Runs muse_tiles.install() right after humming.tune.sm8x is imported. Loaded at interpreter start by
muse_tiles.pth; stdlib only and a no-op unless MUSE_TILES=1 (same one-shot pattern as patches/pov/muse_pov_hook.py)."""
import os
import sys

if os.environ.get("MUSE_TILES", "0") == "1":
    import importlib.abc
    import importlib.util

    _TARGET = "humming.tune.sm8x"

    class _MuseTilesFinder(importlib.abc.MetaPathFinder):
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
                import muse_tiles

                muse_tiles.install(module)

            spec.loader.exec_module = exec_module
            return spec

    sys.meta_path.insert(0, _MuseTilesFinder())
