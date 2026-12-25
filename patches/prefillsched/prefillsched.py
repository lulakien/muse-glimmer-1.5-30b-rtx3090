"""[prefillsched] Which prefill chunk runs, and when, while others decode (scheduler hook, loaded by a .pth).

Three changes to vLLM's Scheduler.schedule(), no model or kernel change:
 1. vLLM drops --prefill-schedule-interval whenever a request is still waiting after a prefill step
    (prefill_capacity_bound). With several agents that is most of the time, and decode falls to one step per chunk.
    Here a chunk of p tokens is always followed by round((N-1) * p / max_num_batched_tokens) decode-only steps.
 2. The prefill with the fewest tokens left runs first, also ahead of a long prompt that is already running.
 3. Waiting requests are ordered by uncached tokens, not by cached depth. A long prompt gains MUSE_PS_AGE tokens of
    priority per second of waiting, so it cannot starve.
MUSE_PREFILLSCHED=1  MUSE_PS_STEPS=16 (N)  MUSE_PS_AGE=300
"""
import os
import sys

if os.environ.get("MUSE_PREFILLSCHED", "0") == "1":
    import importlib.abc
    import importlib.util
    import itertools
    import time

    _N = int(os.environ.get("MUSE_PS_STEPS", "16"))
    _AGE = float(os.environ.get("MUSE_PS_AGE", "300"))

    def _patch(mod):
        cls, S = mod.Scheduler, mod.RequestStatus
        orig = cls.schedule

        def key(left, r, now):
            return left - _AGE * (now - r.arrival_time)  # arrival_time is time.time() (vllm/v1/request.py)

        def fitting(self, order):
            """How many leading requests of `order` the KV pool can take while the running prefills still get every block
            they need. vLLM's admission check sees only today's free blocks: a held prefill would later run out of them,
            preempt itself and start again from token 0."""
            blocks, free = self._inflight_prefill_reserved_blocks(), self.kv_cache_manager.block_pool.get_num_free_blocks()
            for k, r in enumerate(order):
                blocks += self._request_remaining_blocks(r)
                if blocks > free:
                    return k
            return len(order)

        def schedule(self, throttle_prefills=False):
            now, owed = time.time(), getattr(self, "_ps_owed", 0)
            decoding = any(not r.is_prefill_chunk and not self._needs_no_more_steps(r) for r in self.running)
            throttle = decoding and owed > 0
            self.prefill_capacity_bound = False
            held, admit = False, self.max_num_active_reqs
            if not throttle:
                left = {r: r.num_tokens - r.num_computed_tokens for r in self.running if r.is_prefill_chunk}
                # stable: decodes keep their order and stay in front of the prefills
                self.running.sort(key=lambda r: key(left[r], r, now) if r in left else float("-inf"))
                head = list(itertools.islice(self.waiting, 32))
                for r in head:  # a finished JSON grammar makes its request schedulable
                    if r.status == S.WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR:
                        self._handle_blocked_waiting_request(r)
                # only plain waiting requests change places; preempted or blocked ones keep their slot
                slots = [i for i, r in enumerate(head) if r.status == S.WAITING and not r.num_computed_tokens]
                if slots:
                    need = {head[i]: head[i].num_tokens - self.kv_cache_manager.get_num_cached_tokens(head[i]) for i in slots}
                    order = sorted(need, key=lambda r: key(need[r], r, now))
                    if order != list(need):
                        new = list(head)
                        for i, r in zip(slots, order):
                            new[i] = r
                        self.waiting.remove_requests(head)
                        for r in reversed(new):
                            self.waiting.prepend_request(r)
                    # After a hold that admitted nothing (no free KV blocks), let the running prefills go on for a while.
                    if (left and len(self.running) < self.max_num_running_reqs
                            and self.current_step >= getattr(self, "_ps_no_hold", 0)
                            and not any(r.status == S.PREEMPTED for r in head[:slots[0]])):
                        best = key(need[order[0]], order[0], now)
                        longer = [r for r in left if key(left[r], r, now) > best]
                        k = fitting(self, order) if longer else 0
                        if k:
                            admit = len(self.running) + self.num_waiting_for_streaming_input + k
                            for r in longer:  # skip them this one step (schedule() adds 1 to current_step)
                                r.next_decode_eligible_step = self.current_step + 2
                            held = True
            prefilling = {r.request_id for r in self.running if r.is_prefill_chunk}
            # the next step will hold a prefill chunk (patches/adaptk then drafts at full length for it)
            self._ps_next_is_prefill = decoding and owed == 1 and bool(prefilling or self.waiting)
            limit, self.max_num_active_reqs = self.max_num_active_reqs, min(admit, self.max_num_active_reqs)
            try:
                out = orig(self, throttle)
            finally:
                self.max_num_active_reqs = limit
            new = {r.req_id for r in out.scheduled_new_reqs}
            p = sum(n for rid, n in out.num_scheduled_tokens.items() if rid in prefilling or rid in new)
            if held and not p:  # (p > 0 without a new request: a shorter running prefill filled the step)
                self._ps_no_hold = self.current_step + 4 * _N
            if out.total_num_scheduled_tokens:
                self._ps_owed = round((_N - 1) * p / self.scheduler_config.max_num_batched_tokens) if p else max(0, owed - 1)
            return out

        cls.schedule = schedule
        cls._reorder_waiting_by_cached_prefix = lambda self: None  # replaced by the order above
        mod.logger.info("[prefillsched] shortest prefill first, %d steps per full chunk, age %g tok/s", _N, _AGE)

    class _Finder(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path, target=None):
            if name != "vllm.v1.core.sched.scheduler":
                return None
            sys.meta_path.remove(self)
            spec = importlib.util.find_spec(name)
            run = spec.loader.exec_module

            def exec_module(module):
                run(module)
                _patch(module)

            spec.loader.exec_module = exec_module
            return spec

    sys.meta_path.insert(0, _Finder())
