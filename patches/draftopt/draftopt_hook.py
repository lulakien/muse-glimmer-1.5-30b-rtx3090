"""[draftopt tail] Scheduler-side half of MUSE_DRAFT_TAIL=1 (worker half: dflash2_speculator.py). Loaded at
interpreter start by draftopt.pth; stdlib only and a no-op unless MUSE_DRAFT_TAIL=1.

vLLM's DFlashSlidingWindowManager (the drafter's sliding-window KV group) leaves every block below
`num_tokens_main_model - tail_tokens` null (unbacked): the drafter's context K/V is a per-position projection of
the target's hidden states and its attention only reads the last `sliding_window` positions before the query, so
a step only backs the tail it can read. With 2048-token prefill chunks (< tail = 2048 + k * in_flight) that is
every chunk, so each chunk's drafter K/V is projected and written although this request's drafter never reads it
(decode starts at the prompt's end).

This hook extends the null region during prefill to everything below the PROMPT's tail:
    unbacked blocks = max(stock, (prefill_end - tail_tokens) // block_size)   while num_tokens_main_model < prefill_end
(prefill_end = max(num_prompt_tokens, num_tokens - 1), the scheduler's own prefill boundary, set per
allocate_slots call). Null blocks are never written (the worker maps them to PAD slots) and never cached, so a
later request reuses drafter K/V only where it was really written. vLLM's DFlash hit rule needs the drafter blocks
in [L - sliding_window + 1, hit) only, so agent turns that extend a previous conversation keep their full hit (its
last tail + decoded tokens were written); a request that diverges from the middle of an earlier long prompt with
a short suffix gets its hit shortened to about L - sliding_window (it recomputes <= ~2K target tokens), exactly
what stock vLLM does when prefill chunks exceed the tail (e.g. --max-num-batched-tokens 8192).
"""
import os
import sys

if os.environ.get("MUSE_DRAFT_TAIL", "0") == "1":
    import importlib.abc
    import importlib.util

    _CUR: list = []  # prefill_end of the request whose allocate_slots is running (scheduler is single-threaded)

    def _patch_manager(mod):
        cls = mod.DFlashSlidingWindowManager
        orig = cls._num_unbacked_leading_blocks

        def _num_unbacked_leading_blocks(self, num_tokens_main_model):
            n = orig(self, num_tokens_main_model)
            if _CUR and num_tokens_main_model < _CUR[-1]:
                n = max(n, max(_CUR[-1] - self.tail_tokens, 0) // self.block_size)
            return n

        cls._num_unbacked_leading_blocks = _num_unbacked_leading_blocks

    def _patch_kv_manager(mod):
        cls = mod.KVCacheManager
        orig = cls.allocate_slots

        def allocate_slots(self, request, *args, **kwargs):
            _CUR.append(max(request.num_prompt_tokens, request.num_tokens - 1))
            try:
                return orig(self, request, *args, **kwargs)
            finally:
                _CUR.pop()

        cls.allocate_slots = allocate_slots

    _TARGETS = {
        "vllm.v1.core.single_type_kv_cache_manager": _patch_manager,
        "vllm.v1.core.kv_cache_manager": _patch_kv_manager,
    }

    class _DraftOptFinder(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path, target=None):
            patch = _TARGETS.pop(name, None)
            if patch is None:
                return None
            sys.meta_path.remove(self)  # the regular finders locate the module
            try:
                spec = importlib.util.find_spec(name)
            finally:
                if _TARGETS:
                    sys.meta_path.insert(0, self)
            if spec is None or spec.loader is None:
                return spec
            exec_orig = spec.loader.exec_module

            def exec_module(module):
                exec_orig(module)
                patch(module)

            spec.loader.exec_module = exec_module
            return spec

    sys.meta_path.insert(0, _DraftOptFinder())
