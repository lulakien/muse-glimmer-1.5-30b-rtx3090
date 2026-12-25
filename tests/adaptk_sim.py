#!/usr/bin/env python3
"""[adaptk] Replay recorded acceptance through the real AdaptiveK class (CPU, ~20 s): fixed draft lengths against auto.

usage: adaptk_sim.py TRACE15.jsonl [--table patches/adaptk/steptable.json] [--ctx 0]
TRACE15 is a MUSE_ADAPTK_LOG of a MODE=15 run: each step says how many drafts were right before the first miss, so a
request becomes a sequence of right/wrong tokens that any K can be walked over. Results reach the policy two steps late,
as with vLLM's batch queue of 2. One stream: every recorded single-stream request in order, statistics carried over like
in the server. 4 streams: the recorded 4-stream groups; 5: a group plus one stream of the next group.
Limits: the drafts were made at width 15 (a narrower drafter can accept slightly differently) and extra context time is
the MUSE_ADAPTK_CTX model, not a measurement.
"""
import argparse
import importlib.util
import json
import os
from types import SimpleNamespace as NS

HERE = os.path.dirname(os.path.abspath(__file__))
LAG = 2


def load_adaptk(table, ks):
    os.environ.update(MUSE_ADAPTK="/".join(map(str, ks)), MUSE_ADAPTK_TABLE=table, MUSE_ADAPTK_MODE="auto",
                      MUSE_ADAPTK_MODEFILE="", MUSE_ADAPTK_LOG="")
    spec = importlib.util.spec_from_file_location("adaptk", os.path.join(HERE, "..", "patches", "adaptk", "adaptk.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def groups(path, n):
    """[[right/wrong sequence per stream] per group of n parallel requests]"""
    out, cur, last = [], None, None
    with open(path) as fh:
        rows = [json.loads(l) for l in fh]
    for t, reqs, _, seen in rows:
        if reqs != n or len(seen) != n or {k for k, _ in seen} != {15}:
            continue
        if last is None or t - last > 0.1:
            cur = [[] for _ in range(n)]
            out.append(cur)
        last = t
        for s, (_, a) in zip(cur, seen):
            # a full step is 16 tokens; whether a draft of the 16th would have been right is unknown, "yes" keeps K = 15 exact
            s += [True] * a + [a == 15]
    return [g for g in out if min(map(len, g)) > 40]


def replay(mod, groups_, mode, ctx):
    pol = mod.AdaptiveK()
    pol.mode = mode
    tokens = steps = 0
    ms = 0.0
    hist = {}
    for g, seqs in enumerate(groups_):
        n = len(seqs)
        reqs = [NS(request_id=f"{g}.{i}", num_output_tokens=1, num_output_placeholders=0, num_tokens=ctx) for i in range(n)]
        pol.scheduler = NS(running=reqs)
        pos, late = [0] * n, []
        while max(p + 16 - len(s) for p, s in zip(pos, seqs)) < 0:
            k = pol[n]
            acc = []
            for i, s in enumerate(seqs):
                a = 0
                while a < k and s[pos[i] + a]:
                    a += 1
                acc.append(a)
                pos[i] += a + 1
            late.append((k, acc))
            if len(late) > LAG:
                k0, acc0 = late.pop(0)
                ids = [r.request_id for r in reqs]
                pol.observe(None, NS(scheduled_spec_decode_tokens={r: [0] * k0 for r in ids}),
                            NS(req_ids=ids, sampled_token_ids=[[0] * (a + 1) for a in acc0]))
            ms += pol.step_ms(n, k, ctx * n)
            steps += 1
            hist[k] = hist.get(k, 0) + 1
        tokens += sum(pos)
        pol.prune(())
    return tokens / ms * 1e3, tokens / steps / len(groups_[0]), {k: round(v / steps, 2) for k, v in sorted(hist.items())}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("trace")
    ap.add_argument("--table", default=os.path.join(HERE, "..", "patches", "adaptk", "steptable.json"))
    ap.add_argument("--ks", help="draft lengths, e.g. 3/7/11/15 (default: every K of the table)")
    ap.add_argument("--ctx", type=int, default=0, help="context tokens per stream for the MUSE_ADAPTK_CTX term")
    a = ap.parse_args()
    with open(a.table) as fh:
        ks = sorted(int(k) for k in json.load(fh)["ms"]["1"])
    if a.ks:
        ks = sorted(int(k) for k in a.ks.split("/"))
    mod = load_adaptk(a.table, ks)
    one, four = groups(a.trace, 1), groups(a.trace, 4)
    al = lambda g: sum(len(s) for s in g) / sum(s.count(False) for s in g)  # noqa: E731  tokens per miss
    sets = {"1 stream, all": one, "1 stream, low acceptance": [g for g in one if al(g) < 3.3],
            "1 stream, high acceptance": [g for g in one if al(g) >= 3.3], "4 streams": four,
            "4 streams, low acceptance": [g for g in four if al(g) < 3.3], "4 streams, high acceptance": [g for g in four if al(g) >= 3.3],
            "5 streams": [g + h[:1] for g, h in zip(four, four[1:] + four[:1])]}
    for name, gs in sets.items():
        if not gs:
            continue
        fixed = {k: replay(mod, gs, [k], a.ctx)[0] for k in ks}
        best = max(fixed, key=fixed.get)
        line = "  ".join(f"K{k} {v:.0f}" for k, v in fixed.items())
        print(f"{name} ({len(gs)} groups), tok/s total\n  fixed: {line}")
        for d in (0.6, 0.75, 0.85, 0.92, 0.96):
            mod._DECAY = d
            v, alen, hist = replay(mod, gs, "auto", a.ctx)
            print(f"  auto, decay {d}: {v:.0f}  ({100 * v / fixed[best] - 100:+.1f}% vs best fixed K={best})  "
                  f"tok/step/stream {alen:.2f}  K used {hist}")


if __name__ == "__main__":
    main()
