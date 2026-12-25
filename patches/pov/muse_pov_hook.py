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
    _RUNNER = "vllm.v1.worker.gpu.model_runner"

    def _patch_runner(module):
        """Tell muse_pov when no row of the step needs logits (MUSE_POV_SKIP_LAST=1), or only the last (MUSE_POV_LAST_ROW=1)."""
        import muse_pov

        skip, row = (os.environ.get(k, "0") == "1" for k in ("MUSE_POV_SKIP_LAST", "MUSE_POV_LAST_ROW"))
        cls = module.GPUModelRunner
        prepare, execute = cls.prepare_inputs, cls.execute_model

        def prepare_inputs(self, *args, **kwargs):
            b = prepare(self, *args, **kwargs)
            n = b.num_reqs
            if b.has_prefill and b.is_prefilling_np[:n].all():
                end = b.num_computed_tokens_np[:n] + (b.query_start_loc_np[1 : n + 1] - b.query_start_loc_np[:n])
                w = self.prompt_logprobs_worker
                # token_id_scores: prompt_logprob_token_ids without prompt_logprobs also reads every row
                quiet = w is not None and not w.token_id_scores and not w.uses_prompt_logprobs[b.idx_mapping_np[:n]].any()
                muse_pov.NO_LOGITS = quiet and skip and bool((end < b.prefill_len_np[:n]).all())
                muse_pov.LAST_ROW = quiet and row and n == 1 and bool(end[0] >= b.prefill_len_np[0])
            return b

        def execute_model(self, *args, **kwargs):
            try:
                return execute(self, *args, **kwargs)
            finally:
                muse_pov.NO_LOGITS = muse_pov.LAST_ROW = False

        cls.prepare_inputs, cls.execute_model = prepare_inputs, execute_model

    def _install(module):
        import muse_pov

        muse_pov.install(module)

    _HOOKS = {_TARGET: _install}
    if "1" in (os.environ.get("MUSE_POV_SKIP_LAST"), os.environ.get("MUSE_POV_LAST_ROW")):
        _HOOKS[_RUNNER] = _patch_runner

    class _MusePovFinder(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path, target=None):
            hook = _HOOKS.pop(name, None)  # one-shot; the regular finders locate the module
            if hook is None:
                return None
            spec = importlib.util.find_spec(name)
            if spec is None or spec.loader is None:
                return spec
            exec_orig = spec.loader.exec_module

            def exec_module(module):
                exec_orig(module)
                hook(module)

            spec.loader.exec_module = exec_module
            return spec

    sys.meta_path.insert(0, _MusePovFinder())
