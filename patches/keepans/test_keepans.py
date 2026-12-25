"""[keepans] CPU test with vLLM's real coordinator, managers and block pool (torch etc. stubbed). ~20 s, one thread.
usage: python3 -B test_keepans.py   (VLLM_ROOT = a copy of the image's vllm package; TEMPLATE = chat template, needs jinja2)
Block sizes as on our server: 256 for the full group and 3 window groups, 64 for the drafter."""
import datetime, hashlib, importlib.abc, importlib.util, os, random, sys, types
from types import SimpleNamespace as NS
from unittest.mock import MagicMock

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get("VLLM_ROOT") or os.path.expanduser("~/ai/qwen4-35b-3090/ref/vllm-image")
TEMPLATE = os.environ.get("TEMPLATE", os.path.expanduser("~/data/models/muse-glimmer-1.5-30b-w4a16/chat_template.jinja"))
REAL = {"vllm.v1.core." + n for n in ("block_pool", "kv_cache_utils", "single_type_kv_cache_manager", "kv_cache_coordinator")}
REAL |= {"vllm.utils.math_utils", "vllm.v1.kv_cache_interface"}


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
import vllm.utils.gc_utils as gc_utils  # noqa: E402
gc_utils.untracked_list, gc_utils.gc_untrack = list, lambda x: x


def load(turns=None):
    """Fresh coordinator module, stock (None) or through the overlay's own import hook."""
    for n in [n for n in sys.modules if n in REAL or n == "keepans"]:
        del sys.modules[n]
    os.environ.update(MUSE_KEEPANS="0" if turns is None else "1", MUSE_KEEPANS_TURNS=str(turns or 0), MUSE_PIN_DATE="0")
    sys.path[:0] = [HERE]
    import keepans  # noqa: F401
    import vllm.v1.core.kv_cache_coordinator as K
    sys.path.remove(HERE)
    import vllm.v1.core.single_type_kv_cache_manager as S
    import vllm.v1.kv_cache_interface as I
    K.S, K.I = S, I
    assert hasattr(pool(K, 64), "_keepans") == (turns is not None and turns >= 0)
    assert ("_refine_block_mask" in vars(S.SlidingWindowManager)) == (turns is not None)
    return K


def cfg(K, blocks, retain):
    S, I = K.S, K.I
    g = [I.KVCacheGroup({}, S.FullAttentionManager.config(), 256)]
    g += [I.KVCacheGroup({}, S.SlidingWindowManager.config(sliding_window=2048), 256) for _ in range(3)]
    g += [I.KVCacheGroup({}, S.DFlashSlidingWindowManager.config(sliding_window=2048, num_speculative_tokens=10,
                                                                max_in_flight_steps=2, num_lookahead_tokens=10), 64)]
    return I.KVCacheConfig(blocks, [], g, prefix_cache_retention_interval=retain)


def pool(K, blocks, retain=0):
    return K.HybridKVCacheCoordinator(cfg(K, blocks, retain), 262144, 8192, True, False, 1, 256, 64)


class Req:
    n = 0

    def __init__(self, toks):
        Req.n += 1
        self.request_id, self.t, self.num_prompt_tokens, self.block_hashes = str(Req.n), list(toks), len(toks), []
        self.shared_prefix_boundary, self.lora_request, self.status = 0, None, NS(name="RUNNING")
        self.hash()

    def hash(self):
        for i in range(len(self.block_hashes), len(self.t) // 64):
            prev = self.block_hashes[-1] if i else b""
            self.block_hashes.append(hashlib.sha256(prev + repr(self.t[i * 64:i * 64 + 64]).encode()).digest())


def start(c, toks, r=None):
    r = r or Req(toks)
    n = len(r.t)
    blocks, hit, unc = c.find_longest_cache_hit(r.block_hashes, n - 1, n)
    r.shared_prefix_boundary = hit + unc if unc else 0
    r.hit = done = hit
    while done < n:
        k = min(4096, n - done)
        c.remove_skipped_blocks(r.request_id, done)
        if done == hit:
            c.allocate_new_computed_blocks(request_id=r.request_id, new_computed_blocks=blocks, num_local_computed_tokens=hit,
                                           num_external_computed_tokens=0, num_tokens_main_model=done + k)
        c.allocate_new_blocks(r.request_id, done + k + (10 if done + k == n else 0), done + k)
        done += k
        c.cache_blocks(r, done)
    return r


def answer(c, r, toks):
    for i in range(0, len(toks), 5):  # ~5 tokens per step; the last sampled token is never computed
        done = len(r.t) - 1
        c.remove_skipped_blocks(r.request_id, done)
        r.t += toks[i:i + 5]
        r.hash()
        done = len(r.t) - 1
        c.allocate_new_blocks(r.request_id, done + 11, done + 1)
        c.cache_blocks(r, done)


def finish(c, r, status="FINISHED_STOPPED", deferred=False):
    r.status = NS(name=status)
    if deferred:  # async scheduling: the scheduler returns the blocks to the pool later
        blocks = c.pop_blocks_for_free(r)
        return lambda: c.block_pool.free_blocks(reversed(blocks))
    c.free(r)


def turn(c, toks, ans):
    r = start(c, toks)
    answer(c, r, ans)
    finish(c, r)
    return r.hit


def lookup(c, toks):
    return c.find_longest_cache_hit(Req(toks).block_hashes, len(toks) - 1, len(toks))[1]


def check_pool(c):
    q = c.block_pool.free_block_queue
    assert len(q.get_all_free_blocks()) == q.num_free_blocks == c.block_pool.num_gpu_blocks - 1, "blocks leaked"
    if hasattr(c, "_keepans"):
        assert not c._keepans.src, "running requests left over"


def recomputed(K, A, T, turns=25):
    rng = random.Random(1)
    R = lambda n: [rng.randrange(200000) for _ in range(n)]  # noqa: E731
    c, toks, rec = pool(K, 4000), R(20000), []
    for k in range(turns):
        a = R(A)
        hit = turn(c, toks, a)
        rec += [len(toks) - hit] if k else []
        new = T + rng.randrange(-T // 5, T // 5 + 1)
        if k and hasattr(c, "_keepans"):
            assert rec[-1] <= last + 257, (rec[-1], last)  # the new tokens + the unaligned end of the answer
        toks, last = toks + a + R(new), new
    check_pool(c)
    return sum(rec) / len(rec)


def boundary(K):
    """Prompt lengths around a multiple of 256 leave no hole between the prompt tail and the answer."""
    rng = random.Random(3)
    for n in (8191, 8192, 8193, 8447, 8448, 300, 257, 256, 255):
        c, toks, a = pool(K, 1000), [rng.randrange(200000) for _ in range(n)], [rng.randrange(200000) for _ in range(700)]
        turn(c, toks, a)
        want = (n + 700 - 1) // 256 * 256
        assert lookup(c, toks + a + [1] * 50) == want, n
        cut = n + 300  # the client changed the answer at token 300
        assert lookup(c, toks + a[:300] + [1] * 500) == cut // 256 * 256, n


def idle(K, retain=0, blocks=6000, maxt=600, deferred=False):
    """Turns of 4 active 100K agents until an idle 100K agent has lost its prefix."""
    rng = random.Random(2)
    R = lambda n: [rng.randrange(200000) for _ in range(n)]  # noqa: E731
    c, mine, late = pool(K, blocks, retain), R(100000), []
    turn(c, mine, R(1000))
    ag = [R(100000) for _ in range(4)]
    for k in range(maxt):
        j = k % 4
        if len(ag[j]) > 200000:
            ag[j] = ag[j][:60000]
        a = R(1000)
        r = start(c, ag[j])
        assert k < 4 or len(ag[j]) == 60000 or r.hit > len(ag[j]) - 3100, "an active agent lost its prefix"
        answer(c, r, a)
        late.append(finish(c, r, deferred=deferred))
        if deferred and k:
            late.pop(0)()  # freed one turn later
        ag[j] += a + R(1500)
        if lookup(c, mine + R(500)) < 99000:
            return k + 1
    return maxt


def rewind(K, back):
    """Other requests that fit before the prompt `back` turns before the newest one can no longer be answered again."""
    rng = random.Random(4)
    R = lambda n: [rng.randrange(200000) for _ in range(n)]  # noqa: E731
    c, prompts = pool(K, 3000), [R(30000)]
    for _ in range(15):
        turn(c, R(3000), R(50))  # older cached blocks of others
    for _ in range(4):
        a = R(400)
        turn(c, prompts[-1], a)
        prompts.append(prompts[-1] + a + R(3000))
    p = prompts[3 - back]
    want = lookup(c, p)
    assert want > len(p) - 257
    k = 0
    while lookup(c, p) == want:
        turn(c, R(3000), R(50))
        k += 1
    check_pool(c)
    return k


def fork(K):
    """A prompt that two requests continued keeps its tail in normal order."""
    rng = random.Random(6)
    R = lambda n: [rng.randrange(200000) for _ in range(n)]  # noqa: E731
    c, p, a, freed = pool(K, 2000), R(30000), R(400), []
    turn(c, p, a)
    K._freed, orig = freed, c.block_pool.deprioritize_blocks
    c.block_pool.deprioritize_blocks = lambda b: (freed.extend(b), orig(b))
    p2 = p + a + R(3000)
    b1, b2 = start(c, p2), start(c, p + a + R(3000))   # two sub-agents at once
    finish(c, b1)
    finish(c, b2)
    turn(c, p2 + R(3000), R(100))
    turn(c, p2 + R(6000), R(100))
    assert not freed
    check_pool(c)


def odd(K):
    """Preemption, abort and max_tokens=1 keep the bookkeeping clean."""
    rng = random.Random(5)
    R = lambda n: [rng.randrange(200000) for _ in range(n)]  # noqa: E731
    c, p, a = pool(K, 1500), R(20000), R(600)
    turn(c, p, a)
    parent = next(iter(c._keepans.at.values()))
    r = start(c, p + a + R(900))
    answer(c, r, R(300))
    r.status = NS(name="RUNNING")  # the scheduler frees the blocks first and sets PREEMPTED afterwards
    c.free(r)
    assert r.request_id in c._keepans.src and parent.kids == 1
    r = start(c, None, r)
    answer(c, r, R(50))
    finish(c, r)
    assert parent.kids == 1 and len(next(reversed(c._keepans.at.values())).chain) == 2
    r = start(c, p + a + R(700))
    finish(c, r, "FINISHED_ABORTED")
    assert parent.kids == 1
    # t1 rewinds into a long answer, is resumed with a shared-prefix boundary inside its own answer, then t2 rewinds into t1:
    # t2 is shorter than both the first tail's end and that boundary (raised IndexError in the engine before the clamp)
    p = R(20000)
    a = R(3000)
    turn(c, p, a)
    p1, b = p + a[:300] + R(100), R(4000)
    r = start(c, p1)
    answer(c, r, b)
    r.shared_prefix_boundary = 24064
    finish(c, r)
    p2 = p1 + b[:100] + R(50)
    assert turn(c, p2, R(20)) >= len(p1) - 256
    assert lookup(c, p1) >= len(p1) - 256, "the previous turn's tail was released"
    for n in (1, 5, 63, 64, 255, 256, 257):
        turn(c, R(n), [1])
    check_pool(c)


def date():
    import jinja2, jinja2.ext, jinja2.meta, jinja2.nodes, jinja2.sandbox

    class Gen(jinja2.ext.Extension):  # {% generation %} as in vLLM's AssistantTracker
        tags = {"generation"}

        def parse(self, parser):
            parser.stream.skip(1)
            return parser.parse_statements(["name:endgeneration"], drop_needle=True)

    env = jinja2.sandbox.ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[Gen, jinja2.ext.loopcontrols])
    tree = env.parse(open(TEMPLATE).read())
    assert "current_date" in jinja2.meta.find_undeclared_variables(tree), "vLLM would drop current_date"
    sys.modules.pop("keepans", None)
    os.environ.update(MUSE_KEEPANS="0", MUSE_PIN_DATE="1")
    sys.path[:0] = [HERE]
    import keepans
    sys.path.remove(HERE)
    seen = []
    mod = NS(safe_apply_chat_template=lambda mc, tok, conv, **kw: seen.append(kw["current_date"]))
    keepans._patch_date(mod)
    day = [datetime.datetime(2026, 1, 1, 23, 59)]
    keepans.datetime = NS(datetime=NS(now=lambda: day[0]))
    s, u, u2 = {"role": "system", "content": "s"}, {"role": "user", "content": "a"}, {"role": "user", "content": "b"}
    f = mod.safe_apply_chat_template
    f(None, None, [s, u], tools=None)
    day[0] = datetime.datetime(2026, 1, 2, 0, 1)
    f(None, None, [s, u, {"role": "assistant", "content": "x"}, u2], tools=None)   # same conversation
    f(None, None, [s, u2], tools=None)                                             # new conversation
    f(None, None, [s, u], tools=None, current_date="2020-02-02")                   # the client's own date wins
    f(None, None, [s, u], tools=None)                                              # the same first message in a new chat
    assert seen == ["2026-01-01", "2026-01-01", "2026-01-02", "2020-02-02", "2026-01-02"], seen


if __name__ == "__main__":
    arms = {name: load(t) for name, t in (("stock", None), ("tails off", -1), ("keep 0 old turns", 0), ("keep 1 (default)", 1))}
    new = arms["keep 1 (default)"]
    for K in list(arms.values())[1:]:
        boundary(K)
    print("boundary: ok")
    print("tokens prefilled per warm turn        stock  keepans")
    for A, T in ((400, 500), (1000, 500), (1000, 1500), (3000, 500), (256, 8000)):
        print(f"  answer {A:5d}, new text {T:5d}:      {recomputed(arms['stock'], A, T):7.0f}  {recomputed(new, A, T):7.0f}")
    print("turns of 4 active agents until an idle 100K agent goes cold (6,000 blocks):")
    n = {name: idle(K) for name, K in arms.items()}
    print("  " + ", ".join(f"{k}: {v}" for k, v in n.items()) + f", deferred frees: {idle(new, deferred=True)}")
    assert n["keep 1 (default)"] > 2 * n["stock"]
    print("rewind 0/1/2/3 turns, other requests until that prompt is lost (3,000 blocks):")
    for name, K in arms.items():
        print(f"  {name}: {[rewind(K, b) for b in range(4)]}")
    fork(new)
    odd(new)
    print("fork, preemption, abort, tiny prompts: ok")
    date()
    print("date pinned per conversation: ok")
