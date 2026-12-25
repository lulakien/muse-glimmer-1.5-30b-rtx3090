"""[prefillsched] CPU test with vLLM's real AsyncScheduler, KV cache manager and block pool (torch, configs etc. stubbed).
usage: python3 -B test_prefillsched.py   (VLLM_ROOT = a copy of the image's vllm package). One thread, ~30 s.
Two steps in flight and 15 drafts per step (4 accepted) as on the server. Clock: 1 s per full prefill chunk, 20 ms per
decode step. Blocks: 256 tokens for the full group and 3 window groups, 64 for the drafter."""
import contextlib, hashlib, importlib.abc, importlib.util, os, random, sys, types
from collections import deque
from types import SimpleNamespace as NS
from unittest.mock import MagicMock

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get("VLLM_ROOT") or os.path.expanduser("~/ai/qwen4-35b-3090/ref/vllm-image")
REAL = {"vllm.v1.core." + n for n in ("block_pool", "kv_cache_utils", "single_type_kv_cache_manager", "kv_cache_coordinator",
                                      "kv_cache_manager")}
REAL |= {"vllm.v1.core.sched." + n for n in ("scheduler", "async_scheduler", "interface", "output", "request_queue", "utils")}
REAL |= {"vllm.utils.math_utils", "vllm.utils.collection_utils", "vllm.v1.kv_cache_interface", "vllm.v1.request",
         "vllm.v1.token_buffer"}
CHUNK, DRAFTS, ACCEPTED = 4096, 15, 4


class Stub(types.ModuleType):
    def __getattr__(self, n):
        if n.startswith("__"):
            raise AttributeError(n)
        setattr(self, n, MagicMock(name=n))
        return self.__dict__[n]


class Stubs(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def find_spec(self, name, path, target=None):
        if name in REAL:
            return importlib.util.spec_from_file_location(name, os.path.join(ROOT, *name.split(".")[1:]) + ".py")
        if name.split(".")[0] in ("vllm", "torch", "msgspec", "numpy", "transformers"):
            return importlib.util.spec_from_loader(name, self, is_package=True)

    def create_module(self, spec):
        m = Stub(spec.name)
        m.__path__ = []
        return m

    def exec_module(self, m):
        pass


sys.meta_path.insert(0, Stubs())
import numpy  # noqa: E402
import vllm.multimodal.utils  # noqa: E402
import vllm.platforms  # noqa: E402
import vllm.utils  # noqa: E402
import vllm.utils.gc_utils as gc_utils  # noqa: E402
import vllm.v1.structured_output.request as so  # noqa: E402
import vllm.v1.utils as vutils  # noqa: E402

numpy.ndarray = type("ndarray", (), {})
gc_utils.untracked_list, gc_utils.gc_untrack, gc_utils.untrack_long_lists = list, lambda x: x, lambda *a, **k: None
vllm.utils.length_from_prompt_token_ids_or_embeds = lambda ids, emb: len(ids)
vllm.platforms.current_platform.is_xpu = lambda: False
so.StructuredOutputRequest.from_sampling_params = lambda sp: sp.so
vutils.ConstantList = lambda x: x
vutils.record_function_or_nullcontext = lambda name: contextlib.nullcontext()

os.environ.update(MUSE_PREFILLSCHED="1", MUSE_PS_STEPS="16", MUSE_PS_AGE="300")
sys.path[:0] = [HERE]
import prefillsched  # noqa: E402

sys.path.remove(HERE)
import vllm.v1.core.sched.async_scheduler as A  # noqa: E402
import vllm.v1.core.sched.scheduler as SCH  # noqa: E402
import vllm.v1.core.single_type_kv_cache_manager as SM  # noqa: E402
import vllm.v1.kv_cache_interface as I  # noqa: E402
from vllm.v1.request import Request, RequestStatus as S  # noqa: E402

assert SCH.Scheduler.schedule.__module__ == "prefillsched", "the import hook did not run"
clock = [0.0]
prefillsched.time = NS(time=lambda: clock[0])


def scheduler(blocks, seqs):
    g = [I.KVCacheGroup({}, SM.FullAttentionManager.config(), 256)]
    g += [I.KVCacheGroup({}, SM.SlidingWindowManager.config(sliding_window=2048), 256) for _ in range(3)]
    g += [I.KVCacheGroup({}, SM.DFlashSlidingWindowManager.config(
        sliding_window=2048, num_speculative_tokens=DRAFTS, max_in_flight_steps=2, num_lookahead_tokens=DRAFTS), 64)]
    kv = I.KVCacheConfig(blocks, [], g, prefix_cache_retention_interval=0)
    sc = NS(max_num_seqs=seqs, max_num_active_seqs=None, max_num_scheduled_tokens=None, max_num_batched_tokens=CHUNK,
            long_prefill_token_threshold=0, long_prefill_token_threshold_adaptive=False, policy="fcfs", watermark=0.0,
            enable_chunked_prefill=True, scheduler_reserve_full_isl=True, cache_aware_admission_window=0,
            cache_aware_admission_threshold=0.0, max_num_inflight_kv_loads=None, max_async_kv_loads_per_step=None,
            async_scheduling=True)
    vc = NS(scheduler_config=sc, lora_config=None, kv_events_config=None, ec_events_config=None, kv_transfer_config=None,
            ec_transfer_config=None, is_mm_encoder_only=False, max_concurrent_batches=2, max_in_flight_tokens=2 * CHUNK,
            num_scheduled_spec_tokens=DRAFTS, num_lookahead_tokens=DRAFTS, num_prefill_lookahead_tokens=1,
            num_hash_lookahead_tokens=0, watermark_config=None, ec_manager_config=MagicMock(),
            cache_config=NS(num_gpu_blocks=blocks, enable_prefix_caching=True, enable_mamba_shared_prefix_checkpoint=False),
            model_config=NS(uses_mrope=False, is_encoder_decoder=False, max_model_len=196608, runner_type="generate",
                            is_diffusion=False, supports_multimodal_inputs=False, return_sampling_mask=False),
            parallel_config=NS(data_parallel_index=0, decode_context_parallel_size=1, pipeline_parallel_size=1,
                               data_parallel_size=1),
            observability_config=NS(per_request_spec_decode_metrics="none", kv_cache_metrics=False,
                                    enable_logging_iteration_details=False),
            speculative_config=NS(max_num_new_slots_for_drafting=0, num_speculative_tokens_per_batch_size=None),
            profiler_config=NS(profiler=None), aux_output_config=NS(enabled=False))
    SCH.PPMicrobatchCap.create = lambda *a: None
    som = NS(accept_tokens=lambda r, t: True)
    return A.AsyncScheduler(vc, kv, som, block_size=256, hash_block_size=64)


class Engine:
    """EngineCore's loop: schedule, then process the oldest result once two steps are in flight."""

    def __init__(self, blocks, seqs=4):
        self.s, self.flying, self.steps, self.done, self.rng = scheduler(blocks, seqs), deque(), [], [], random.Random(1)
        self.total = self.s.kv_cache_manager.block_pool.get_num_free_blocks()
        self.reqs = {}

    def tokens(self, n):
        return [self.rng.randrange(200000) for _ in range(n)]

    def add(self, name, toks, out=8, grammar=None):
        def hasher(r):
            new = []
            for i in range(len(r.block_hashes), r.num_tokens // 64):
                prev = new[-1] if new else r.block_hashes[-1] if i else b""
                new.append(hashlib.sha256(prev + repr(r._all_token_ids[i * 64:i * 64 + 64]).encode()).digest())
            return new

        sp = NS(max_tokens=out, extra_args=None, so=grammar, skip_reading_prefix_cache=False, prompt_logprobs=None,
                prompt_logprob_token_ids=None, num_logprobs=None, repetition_detection=None, min_tokens=0, eos_token_id=None,
                stop_token_ids_set=set(), ignore_eos=True, trace_decode_token_ids=None)
        r = Request(name, self.tokens(toks) if isinstance(toks, int) else toks, sp, None, arrival_time=clock[0],
                    block_hasher=hasher)
        self.s.add_request(r)
        self.reqs[name] = r
        return r

    def step(self):
        queued = [r.request_id for r in self.s.waiting]
        out = self.s.schedule()
        sched = dict(out.num_scheduled_tokens)
        for r in out.scheduled_new_reqs:
            queued.remove(r.req_id)
        for r in self.s.waiting:  # nothing lost, nothing twice; only a preemption adds one
            assert r.request_id in queued or r.status == S.PREEMPTED, r.request_id
        ids = [r.request_id for r in self.s.waiting]
        assert len(ids) == len(set(ids)) and set(queued) <= set(ids), (queued, ids)
        toks = {}
        for rid in sched:
            r = self.s.requests[rid]
            toks[rid] = [] if r.is_prefill_chunk else [7] * (1 + min(ACCEPTED, len(out.scheduled_spec_decode_tokens.get(rid, ()))))
        self.steps.append(sched)
        self.flying.append((out, toks))
        clock[0] += max(0.02, sum(sched.values()) / CHUNK)
        if len(self.flying) == 2 or not sched:
            self.drain(1)
        return sched

    def drain(self, n=2):
        while self.flying and n:
            out, toks = self.flying.popleft()
            ids = list(toks)
            self.s.update_from_output(out, NS(
                req_ids=ids, sampled_token_ids=[list(toks[i]) for i in ids], logprobs=None, prompt_logprobs_dict={},
                prompt_token_id_logprobs_dict={}, num_drafted_tokens_per_req=None, num_verified_tokens_per_req=None,
                pooler_output=None, num_nans_in_logits=None, kv_connector_output=None, ec_connector_output=None,
                cudagraph_stats=None, sampling_masks=None, iteration_records=None))
            self.done += [i for i, r in self.reqs.items() if r.is_finished() and i not in self.done]
            n -= 1

    def until(self, cond, limit=3000):
        for _ in range(limit):
            if cond():
                return self
            self.step()
        raise AssertionError(f"stuck: running {[r.request_id for r in self.s.running]}, "
                             f"waiting {[(r.request_id, r.status.name) for r in self.s.waiting]}")

    def finish(self):
        self.until(lambda: not self.s.requests)
        self.drain()
        pool = self.s.kv_cache_manager.block_pool
        assert pool.get_num_free_blocks() == self.total, "blocks leaked"
        assert not self.s.running and not self.s.waiting and not self.s._inflight_prefills
        return self

    def names(self):
        return [r.request_id for r in self.s.waiting]


def without_check(on=True):
    """fitting() -> everything: the scheduler as it was before the fix."""
    f = SCH.Scheduler.schedule
    cell = f.__closure__[f.__code__.co_freevars.index("fitting")]
    old, cell.cell_contents = cell.cell_contents, (lambda self, order: len(order)) if on else cell.cell_contents
    return lambda: setattr(cell, "cell_contents", old)


def long_vs_short(blocks, a=180000, b=(120000,), at=40000, out=4000):
    """The short ones answer with `out` tokens, so that they still hold their blocks while A prefills its rest."""
    e = Engine(blocks)
    A_ = e.add("A", a)
    e.until(lambda: A_.num_computed_tokens >= at)
    first = e.mark = len(e.steps)
    for i, n in enumerate(b):
        e.add(f"B{i}", n, out)
    e.step()
    held = "A" not in e.steps[first]
    e.finish()
    return held, A_.num_preemptions, e


def before(e, x, y):
    """Prompt tokens of x computed before y's first step after `mark`."""
    end = next(i for i, s in enumerate(e.steps) if i >= e.mark and y in s)
    return sum(s.get(x, 0) for s in e.steps[:end])


def case_a():
    small, big = 1200, 2400  # ~266K tokens (1 GPU) / ~530K
    held, pre, e = long_vs_short(small)
    assert not held and pre == 0 and before(e, "A", "B0") > 180000 - CHUNK, (held, pre)
    held, pre, e = long_vs_short(big)
    assert held and pre == 0 and before(e, "B0", "A") > 120000 - CHUNK, (held, pre)
    undo = without_check()
    try:
        held, pre, old = long_vs_short(small)
    finally:
        undo()
    assert held and pre > 0, "the old scheduler should preempt A here: this case proves nothing"
    print(f"a: 180K held at 40K + 120K: fits -> held, no fit -> runs on; without the check: A preempted {pre}x: ok")


def case_b():
    """Each short one fits next to A, both together do not; one prefill step could admit both."""
    a, b = 180000, (1800, 1900)
    one = need_blocks(a, 40960, b[:1])
    both = need_blocks(a, 40960, b)
    assert both > one
    for blocks, admitted in ((both + 40, {"B0", "B1"}), ((one + both) // 2 + 1, {"B0"}), (one - 40, set())):
        held, pre, e = long_vs_short(blocks, a, b)
        assert held == bool(admitted) and pre == 0 and set(e.steps[e.mark]) - {"A"} == admitted, (blocks, held, pre, e.steps[e.mark])
    # a long prompt that does not fit must not keep a short one waiting
    held, pre, e = long_vs_short(1200, a, (120000, 1000))
    assert held and pre == 0 and set(e.steps[e.mark]) == {"B1"}, (held, pre, e.steps[e.mark])
    print("b: two short requests, room for one: one admitted; 120K + 1K waiting: only the 1K one passes A: ok")


def need_blocks(a, at, shorts):
    """Pool size that just fits A at `at` tokens and these waiting requests."""
    e = Engine(4000)
    A_ = e.add("A", a)
    e.until(lambda: A_.num_computed_tokens >= at)
    used = e.total - e.s.kv_cache_manager.block_pool.get_num_free_blocks()
    rs = [e.add(f"B{i}", n) for i, n in enumerate(shorts)]
    return 1 + used + e.s._inflight_prefill_reserved_blocks() + sum(e.s._request_remaining_blocks(r) for r in rs)


def case_c():
    for ready in (True, False):
        e = Engine(4000, seqs=1)  # one slot: the queue is reordered, nobody is admitted
        A_ = e.add("A", 100000)
        e.until(lambda: A_.num_computed_tokens >= 8192)
        g = NS(grammar=None, reasoning_ended=None)
        e.add("p50", 50000)
        e.add("json", 1000, grammar=g)
        e.add("p20", 20000)
        e.add("p30", 30000)
        assert e.reqs["json"].status == S.WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR
        g.grammar = object() if ready else None
        e.step()
        want = ["json", "p20", "p30", "p50"] if ready else ["p20", "json", "p30", "p50"]
        assert e.names() == want, (ready, e.names())
        g.grammar = object()
        e.finish()
        assert sorted(e.done) == ["A", "json", "p20", "p30", "p50"], e.done
    e = Engine(4000)  # free slots: a ready grammar request overtakes A, one that is not ready at the head blocks nobody
    A_ = e.add("A", 100000)
    e.until(lambda: A_.num_computed_tokens >= 8192)
    g = NS(grammar=None, reasoning_ended=None)
    e.add("json", 1000, grammar=g)
    e.add("p1", 1100)
    s = e.step()
    assert "p1" in s and "json" not in s and "A" not in s and e.names() == ["json"], (s, e.names())
    g.grammar = object()
    s = e.until(lambda: "json" in e.steps[-1], 40).steps[-1]
    assert A_.is_prefill_chunk
    e.finish()
    print("c: grammar request among plain ones, ready / not ready: ok")


def case_d():
    e = Engine(4000)
    A_, P = e.add("A", 100000), e.add("P", 3000, 400)
    e.until(lambda: P.num_output_tokens > 20 and A_.num_computed_tokens >= 8192 and A_.is_prefill_chunk)
    e.drain()
    e.s.running.remove(P)
    e.s._preempt_request(P, 0.0)
    e.add("p50", 50000)
    e.add("p1", 1000)
    e.s._ps_owed = 0
    s = e.step()
    assert "A" in s and e.names()[0] == "P" and e.names() == ["P", "p1", "p50"], (s, e.names())
    e.finish()
    assert P.num_output_tokens == 400
    print("d: preempted request at the queue head keeps its place, nothing is held for those behind it: ok")


def case_e():
    e = Engine(4000)
    for i in range(3):
        e.add(f"d{i}", 500, 4000)
    e.until(lambda: all(r.num_output_tokens > 5 for r in e.reqs.values()))
    A_ = e.add("A", 60000)
    first = len(e.steps)
    e.until(lambda: not A_.is_prefill_chunk and A_.num_computed_tokens)
    chunks = [i for i, s in enumerate(e.steps) if i >= first and "A" in s]
    gaps = [b - a - 1 for a, b in zip(chunks, chunks[1:])]
    assert len(gaps) > 10 and set(gaps) == {15}, gaps
    assert all(len([n for n in s if n != "A"]) == 3 for s in e.steps[first:chunks[-1]]), "a decode was skipped"
    e.finish()
    print(f"e: 3 agents decoding, {len(chunks)} chunks of a 60K prompt: 15 decode-only steps after each: ok")


def case_f():
    e = Engine(4000)
    A_ = e.add("A", 150000)
    e.until(lambda: A_.num_computed_tokens >= 20000)
    e.add("B", 30000)
    s = e.step()
    assert "B" in s and "A" not in s
    e.s.finish_requests("A", S.FINISHED_ABORTED)
    e.add("C", 2000)
    e.finish()
    assert set(e.done) == {"A", "B", "C"} and e.reqs["B"].num_output_tokens == e.reqs["C"].num_output_tokens == 8
    print("f: abort of a held prefill, the others finish, no block leaked: ok")


def edge():
    """Every pool size around the point where the waiting request fits: a held prefill must never be preempted."""
    start, bad, helds = need_blocks(180000, 40960, (120000,)), [], 0
    for blocks in range(start - 4, start + 100, 12):
        held, pre, _ = long_vs_short(blocks)
        helds += held
        if held and pre:
            bad.append(blocks - start)
    assert helds, "no pool size with a hold"
    assert not bad, f"A was held and later preempted with {bad} blocks more than the check asks for"
    print("edge: no preemption after a hold at any pool size around the limit: ok")


def case_load():
    """12 clients, mixed lengths, aborts: no step may run a long prefill while a clearly shorter request waits (free slot)."""
    for seed in range(3):
        rng, e, live, n = random.Random(seed), Engine(20000, seqs=8), {}, 0
        for _ in range(900):
            for w in range(12):
                if w not in live or live[w].is_finished():
                    size = 50 + int(60000 * rng.random() ** 2) if rng.random() < 0.6 else rng.choice([50, 900, 5000])
                    live[w] = e.add(f"r{n}", size, rng.choice([1, 8, 60, 300]))
                    n += 1
            if rng.random() < 0.03 and not (r := rng.choice(list(live.values()))).is_finished():
                e.s.finish_requests(r.request_id, S.FINISHED_ABORTED)
            left = {r.request_id: r.num_tokens - r.num_computed_tokens for r in e.s.running if r.is_prefill_chunk}
            slot, now = len(e.s.running) < 8, clock[0]
            sched = e.step()
            for rid, l in left.items():
                age = 300 * (now - e.reqs[rid].arrival_time)
                late = [r.request_id for r in e.s.waiting if r.num_tokens - 300 * (now - r.arrival_time) < l - age - CHUNK]
                assert not (slot and late and sched.get(rid, 0) > 1000), (seed, rid, l, late)
    print(f"load: 12 clients on 8 slots, {n} requests in the last run: never a long prefill before a short one: ok")


if __name__ == "__main__":
    for case in (case_a, case_b, case_c, case_d, case_e, case_f, edge, case_load):
        case()
