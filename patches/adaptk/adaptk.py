"""[adaptk] Draft length per step from recent acceptance (scheduler side; loaded by adaptk.pth, no-op without MUSE_ADAPTK).

vLLM's dynamic speculative decoding looks the draft length K up by batch size. This replaces the lookup: every request
keeps decayed counts of accepted tokens and of rejections, p = accepted / (accepted + rejections) is the maximum-
likelihood per-token acceptance of drafts that stop at the first miss (a fully accepted draft counts no miss), and the
step takes the K of MUSE_ADAPTK that maximizes expected tokens per millisecond:
    sum_i (1 - p_i^(K+1)) / (1 - p_i)  /  ms(streams, K)
ms is a measured table (steptable.json, written by tests/adaptk_calib.py --fit), because the cost is a staircase: 16 rows
take 18.8 ms, 20 rows 22.5 and 32 rows 25.7. K = 10 costs the same as K = 11, hence lengths with K + 1 = 4, 8, 12, 16. Long contexts add MUSE_ADAPTK_CTX. The K picked while scheduling step s
is verified in step s+1 and has seen the results up to step s-2.
The target model verifies every token, so outputs do not depend on K beyond batch-shape rounding.

  MUSE_ADAPTK        draft lengths, e.g. 3/7/11/15; the largest must equal num_speculative_tokens
  MUSE_ADAPTK_TABLE  step-time table (JSON), measured with MUSE_DRAFT_KWIDTH=1
  MUSE_ADAPTK_CTX    ms per 65,536 context tokens (all streams): for every K / on top for K > 7
  MUSE_ADAPTK_DECAY  decay of the counts per step
  MUSE_ADAPTK_MODE   auto | cycle (each K for 8 steps in turn, for calibration) | fixed K by streams: 7, or 11/7 = 11
                     for one stream and 7 for more
  MUSE_ADAPTK_MODEFILE  file with a mode, read every step: A/B runs inside one boot (scripts/adaptk_ab.sh)
  MUSE_ADAPTK_LOG    JSON lines per step: time, requests, tokens scheduled, [K verified, accepted] per request
"""
import os
import sys

_KS = sorted({int(k) for k in os.environ.get("MUSE_ADAPTK", "").replace("/", " ").split()})

if _KS:
    import importlib.abc
    import importlib.util
    import json
    import time

    _TABLE = os.environ.get("MUSE_ADAPTK_TABLE", "/adaptk/steptable.json")
    _CTX, _CTX_WIDE = (float(x) / 65536 for x in os.environ.get("MUSE_ADAPTK_CTX", "0.8/0.55").split("/"))
    _DECAY = float(os.environ.get("MUSE_ADAPTK_DECAY", "0.75"))
    _MODE = os.environ.get("MUSE_ADAPTK_MODE", "auto")
    _MODEFILE = os.environ.get("MUSE_ADAPTK_MODEFILE", "")
    _LOG = os.environ.get("MUSE_ADAPTK_LOG", "")
    _P0, _W0 = 0.75, 1.0  # prior acceptance and its weight (trials)

    def _load_table(path):  # {streams: {K: ms}}
        with open(path) as fh:
            t = {int(n): {int(k): float(v) for k, v in row.items()} for n, row in json.load(fh)["ms"].items()}
        assert set(t) == set(range(1, max(t) + 1)) and all(set(_KS) <= set(row) for row in t.values()), \
            f"{path} must hold every K of MUSE_ADAPTK for 1..n streams"
        return t

    def _parse_mode(text):  # "auto", "cycle" or a list of K by stream count; None if invalid
        if text in ("auto", "cycle"):
            return text
        ks = [int(k) for k in text.split("/") if k.isdigit()]
        return ks if ks and set(ks) <= set(_KS) and len(ks) == text.count("/") + 1 else None

    class AdaptiveK:
        """Stands in for Scheduler.dynamic_sd_lookup: [number of scheduled requests] -> K."""

        def __init__(self):
            self.table = _load_table(_TABLE)
            self.mode_text, self.mode = _MODE, _parse_mode(_MODE)
            assert self.mode, f"bad MUSE_ADAPTK_MODE {_MODE!r}"
            self.reset()
            self.scheduler = None
            self.calls = 0
            self.log = open(_LOG, "a", buffering=1) if _LOG else None

        def reset(self):
            self.stats = {}  # request id -> [accepted, trials], decayed
            self.prior = [_P0 * 20.0, 20.0]  # the same over all requests, decayed slowly: a new request starts there

        def poll_mode(self):
            try:
                with open(_MODEFILE) as fh:
                    text = fh.read().strip()
            except OSError:
                return
            if text != self.mode_text and _parse_mode(text):  # a half-written or wrong file keeps the current mode
                self.mode_text, self.mode = text, _parse_mode(text)
                self.reset()

        def step_ms(self, n, k, ctx):
            return self.table[min(n, len(self.table))][k] + ctx * (_CTX + (_CTX_WIDE if k > 7 else 0.0))

        def __getitem__(self, n):
            self.calls += 1
            if _MODEFILE:
                self.poll_mode()
            if self.mode == "cycle":
                return _KS[self.calls // 8 % len(_KS)]
            if self.mode != "auto":
                return self.mode[min(n, len(self.mode)) - 1]
            if getattr(self.scheduler, "_ps_next_is_prefill", False):
                return _KS[-1]  # verified inside a ~1 s prefill step, where extra rows cost next to nothing
            p0 = self.prior[0] / self.prior[1]
            ps, ctx = [], 0
            for r in self.scheduler.running:
                if r.num_output_tokens or r.num_output_placeholders:  # n also counts prompts still being prefilled
                    acc, trials = self.stats.get(r.request_id, (0.0, 0.0))
                    ps.append(min(0.995, (acc + p0 * _W0) / (trials + _W0)))
                    ctx += r.num_tokens
            ps = ps or [min(0.995, p0)]
            return max(_KS, key=lambda k: sum((1 - p ** (k + 1)) / (1 - p) for p in ps) / self.step_ms(len(ps), k, ctx))

        def observe(self, scheduler, out, result):
            seen = []
            index = {r: i for i, r in enumerate(result.req_ids)}
            for rid, drafts in out.scheduled_spec_decode_tokens.items():
                idx = index.get(rid)
                toks = result.sampled_token_ids[idx] if idx is not None and result.sampled_token_ids else None
                if not drafts or not toks:
                    continue
                acc, k = len(toks) - 1, len(drafts)
                s = self.stats.setdefault(rid, [0.0, 0.0])
                s[0] = s[0] * _DECAY + acc
                s[1] = s[1] * _DECAY + acc + (acc < k)
                self.prior[0] = self.prior[0] * 0.98 + acc
                self.prior[1] = self.prior[1] * 0.98 + acc + (acc < k)
                seen.append((k, acc))
            if self.log and seen:
                self.log.write(json.dumps([round(time.perf_counter(), 5), len(out.num_scheduled_tokens),
                                           out.total_num_scheduled_tokens, seen]) + "\n")

        def prune(self, live):
            for rid in [r for r in self.stats if r not in live]:
                del self.stats[rid]

    def _patch_scheduler(mod):
        cls = mod.Scheduler
        init, update = cls.__init__, cls.update_from_output

        def __init__(self, *a, **kw):
            init(self, *a, **kw)
            if self.dynamic_sd_lookup is None:  # vLLM only looks K up (and captures a graph per K) with a schedule
                raise ValueError("[adaptk] MUSE_ADAPTK needs a draft schedule to replace: start with SPEC=dflash2 "
                                 f"NSPEC={max(_KS)} SPEC_SCHEDULE=[[1,8,{max(_KS)}]], or set MUSE_ADAPTK= (empty)")
            if self.num_spec_tokens and self.dynamic_sd_lookup is not None:
                assert max(_KS) == self.num_spec_tokens, "MUSE_ADAPTK: largest K must equal num_speculative_tokens"
                self.dynamic_sd_lookup = AdaptiveK()
                self.dynamic_sd_lookup.scheduler = self
                mod.logger.info("[adaptk] draft length from %s, mode %s, table %s, decay %g", _KS, _MODE, _TABLE, _DECAY)

        def update_from_output(self, scheduler_output, model_runner_output):
            k = self.dynamic_sd_lookup
            if isinstance(k, AdaptiveK):
                k.observe(self, scheduler_output, model_runner_output)
            r = update(self, scheduler_output, model_runner_output)
            if isinstance(k, AdaptiveK):
                k.prune(self.requests)
            return r

        cls.__init__, cls.update_from_output = __init__, update_from_output

    def _patch_config(mod):
        cls = mod.VllmConfig
        orig = cls.get_decode_cudagraph_query_lens

        def get_decode_cudagraph_query_lens(self, decode_query_len):  # a graph for every K at every batch size
            lens = orig(self, decode_query_len)
            extra = decode_query_len - self.num_speculative_tokens
            sc = self.speculative_config
            if sc is None or not sc.uses_dynamic_speculative_decoding() or extra <= 0:
                return lens
            return {k + extra: self.scheduler_config.max_num_seqs for k in _KS}

        cls.get_decode_cudagraph_query_lens = get_decode_cudagraph_query_lens

    _TARGETS = {"vllm.v1.core.sched.scheduler": _patch_scheduler, "vllm.config.vllm": _patch_config}

    class _Finder(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path, target=None):
            patch = _TARGETS.pop(name, None)
            if patch is None:
                return None
            spec = importlib.util.find_spec(name)
            if spec is None or spec.loader is None:
                return spec
            run = spec.loader.exec_module

            def exec_module(module):
                run(module)
                patch(module)

            spec.loader.exec_module = exec_module
            return spec

    sys.meta_path.insert(0, _Finder())
