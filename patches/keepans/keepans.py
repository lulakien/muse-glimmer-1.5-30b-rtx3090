"""[keepans] Reuse the previous answer's KV on the next turn (scheduler hook, loaded by keepans.pth; no replaced files).

With --prefix-cache-retention-interval 0 vLLM keeps sliding-window and drafter KV only at the end of each prompt, so
the next turn prefills the whole last answer again.
 MUSE_KEEPANS=1        also keep the blocks from the prompt end (rounded down to the 256-token hit alignment) to the end
                       of the answer: every point of the answer is then a valid hit.
 MUSE_KEEPANS_TURNS=1  when a request that extends a conversation finishes, the window tails of turns more than this many
                       back go to BlockPool.deprioritize_blocks: still usable, but evicted before normal LRU blocks, so
                       idle agents stay cached longer. A prompt that two requests continued keeps its tail in normal
                       order. -1 = off. vLLM does the same for Mamba states (_deprioritize_superseded_state).
 MUSE_PIN_DATE=1       the chat template writes today's date into the system prompt, so every conversation goes cold when
                       the date changes (00:00 UTC in the container = 03:00 in Istanbul). Keep the date of a
                       conversation's first request instead; conversation = tools + messages up to the first user message.
"""
import os
import sys

_KEEP = os.environ.get("MUSE_KEEPANS", "0") == "1"
_DATE = os.environ.get("MUSE_PIN_DATE", "0") == "1"

if _KEEP or _DATE:
    import datetime
    import hashlib
    import importlib.abc
    import importlib.util
    import json
    import logging

    _TURNS = int(os.environ.get("MUSE_KEEPANS_TURNS", "1"))
    _log = logging.getLogger("vllm.keepans")

    class _Tail:
        """Window blocks kept at one prompt end: positions [lo, end) in tokens, and how many requests continued it."""
        __slots__ = ("lo", "end", "kids", "chain")

    class _Turns:
        def __init__(self, coord, sw, get_block_hash):
            self.c, self.pool, self.get_block_hash = coord, coord.block_pool, get_block_hash
            self.windows = [m for m in coord.single_type_managers if isinstance(m, sw)]
            self.at = {}    # block hash at a hit position in [prompt end, answer end] -> _Tail
            self.src = {}   # running request id -> _Tail it continues, or None

        def started(self, rid, blocks, hit):
            if rid in self.src:  # resumed after a preemption
                return
            last = next((b[-1] for b in blocks if b and not b[-1].is_null and b[-1].block_hash), None) if hit else None
            t = self.src[rid] = self.at.get(self.get_block_hash(last.block_hash)) if last is not None else None
            if t is not None:
                t.kids += 1

        def finished(self, request):
            status = request.status.name
            if not status.startswith("FINISHED"):  # preempted: it comes back
                return
            src = self.src.pop(request.request_id, None)
            if status not in ("FINISHED_STOPPED", "FINISHED_LENGTH_CAPPED", "FINISHED_REPETITION"):
                if src is not None:
                    src.kids -= 1
                return
            align, step, hashes = self.c._cache_hit_alignment_tokens, self.pool.hash_block_size, request.block_hashes
            prompt = max(0, request.num_prompt_tokens - max(1, self.pool.num_hash_lookahead_tokens)) // align * align
            t = _Tail()
            t.kids, t.end = 0, len(hashes) * step
            reach = max(-(-m.num_retained_tokens // m.block_size) * m.block_size for m in self.windows)
            # the tail of a prefix shared with other conversations is not this turn's to give away
            # (after a preemption that boundary can lie in the answer: never start past the prompt)
            t.lo = min(prompt, max(prompt - reach, (request.shared_prefix_boundary or 0) // align * align, 0))
            chain = (src.chain if src is not None and src.kids == 1 else []) + [t]
            while len(chain) > 1 + _TURNS:
                old = chain.pop(0)
                if old.kids <= 1:
                    self.release(hashes, old.lo, min(old.end, chain[0].lo))
            t.chain = chain
            for p in range(max(prompt, align), t.end + 1, align):
                self.at.pop(hashes[p // step - 1], None)
                self.at[hashes[p // step - 1]] = t
            while len(self.at) > self.pool.num_gpu_blocks:
                del self.at[next(iter(self.at))]

        def release(self, hashes, lo, hi):
            step, stale = self.pool.hash_block_size, []
            hi = min(hi, len(hashes) * step)
            for m in self.windows:
                for i in range(lo // m.block_size, hi // m.block_size):
                    b = self.pool.get_cached_block(hashes[(i + 1) * m.block_size // step - 1], [m.kv_cache_group_id])
                    if b:
                        stale += b
            self.pool.deprioritize_blocks(stale)

    def _patch_cache(mod):
        from vllm.v1.core.kv_cache_utils import get_block_hash
        from vllm.v1.core.single_type_kv_cache_manager import SlidingWindowManager as SW

        def _refine_block_mask(self, request, start_block, end_block, block_mask):
            if block_mask is not None:  # None = every block is kept already
                align = self.cache_hit_alignment_tokens
                first = request.num_prompt_tokens // align * align // self.block_size
                for i in range(max(start_block, first), end_block):
                    block_mask[i - start_block] = True
            return block_mask

        SW._refine_block_mask = _refine_block_mask  # DFlashSlidingWindowManager (drafter KV) inherits it
        _log.info("[keepans] answers stay in the prefix cache; tails older than %d turn(s) are evicted first", _TURNS)
        if _TURNS < 0:
            return
        cls = mod.HybridKVCacheCoordinator
        init, alloc, free, pop = cls.__init__, cls.allocate_new_computed_blocks, cls.free, cls.pop_blocks_for_free

        def __init__(self, *a, **k):
            init(self, *a, **k)
            self._keepans = _Turns(self, SW, get_block_hash)

        def allocate_new_computed_blocks(self, request_id, new_computed_blocks, num_local_computed_tokens, *a, **k):
            self._keepans.started(request_id, new_computed_blocks, num_local_computed_tokens)
            return alloc(self, request_id, new_computed_blocks, num_local_computed_tokens, *a, **k)

        def free_(self, request):
            free(self, request)
            self._keepans.finished(request)

        def pop_blocks_for_free(self, request):  # an in-flight step still uses the blocks; the scheduler frees them later
            blocks = pop(self, request)
            self._keepans.finished(request)
            return blocks

        cls.__init__, cls.allocate_new_computed_blocks = __init__, allocate_new_computed_blocks
        cls.free, cls.pop_blocks_for_free = free_, pop_blocks_for_free

    def _patch_date(mod):
        orig, dates = mod.safe_apply_chat_template, {}

        def safe_apply_chat_template(model_config, tokenizer, conversation, **kw):
            if "current_date" not in kw:
                n = next((i for i, m in enumerate(conversation) if m["role"] == "user"), len(conversation) - 1) + 1
                key = hashlib.sha256(json.dumps([kw.get("tools"), conversation[:n]], default=str).encode()).digest()
                known = dates.pop(key, None) if len(conversation) > n else None  # a first message starts a new chat: today
                kw["current_date"] = dates[key] = known or datetime.datetime.now().strftime("%Y-%m-%d")
                while len(dates) > 4096:
                    dates.pop(next(iter(dates)), None)
            return orig(model_config, tokenizer, conversation, **kw)

        mod.safe_apply_chat_template = safe_apply_chat_template
        _log.info("[keepans] the date in the system prompt stays fixed per conversation")

    class _Finder(importlib.abc.MetaPathFinder):
        def __init__(self, name, patch):
            self.name, self.patch = name, patch

        def find_spec(self, name, path, target=None):
            if name != self.name:
                return None
            sys.meta_path.remove(self)
            spec = importlib.util.find_spec(name)
            if spec is None or spec.loader is None:
                return spec
            run = spec.loader.exec_module

            def exec_module(module):
                run(module)
                self.patch(module)

            spec.loader.exec_module = exec_module
            return spec

    if _KEEP:
        sys.meta_path.insert(0, _Finder("vllm.v1.core.kv_cache_coordinator", _patch_cache))
    if _DATE:
        sys.meta_path.insert(0, _Finder("vllm.renderers.hf", _patch_date))
