#!/usr/bin/env python3
"""[sampdraft] compare.py BASE.json X.json ...    acceptance and speed of agent_replay runs; files named base* are pooled as the
                                              baseline. Ranges: 90% bootstrap over turns (the answers differ per run).
              compare.py ranks LOG0 LOG1      the MUSE_DRAFT_RANKLOG files of the two GPUs, line by line"""
import json
import os
import random
import sys

KINDS = ("reasoning", "call")


def ranks(a, b):
    a, b = (open(f).read().split("\n")[:-1] for f in (a, b))
    n = min(len(a), len(b))                          # the container is killed: one file may be a few steps longer
    bad = [i for i in range(n) if a[i] != b[i]]
    print(f"{n} steps compared ({len(a)} / {len(b)} logged), {len(bad)} differ")
    for i in bad[:3]:
        print(f"  step {i}\n    gpu0 {a[i]}\n    gpu1 {b[i]}")
    sys.exit(bool(bad) or n == 0)


def load(path):
    """Per turn: {kind: (tokens, steps, ms)}; single-agent turns only, the first chunk of a turn has no gap."""
    turns = []
    for r in json.load(open(path))["turns"]["solo"]:
        t = {k: [0, 0, 0.0] for k in KINDS}
        for kind, n, gap in r["steps"]:
            if kind in t and gap is not None:
                t[kind][0] += n; t[kind][1] += 1; t[kind][2] += gap
        turns.append(t)
    return turns


def stat(turns, kind):
    n, s, ms = (sum(t[kind][i] for t in turns) for i in range(3))
    return (n / s, n / ms * 1e3, n) if s else (float("nan"), float("nan"), 0)


def ratio(x, base, kind, i, rng, reps=1000):
    v = sorted(stat(rng.choices(x, k=len(x)), kind)[i] / stat(rng.choices(base, k=len(base)), kind)[i] for _ in range(reps))
    return stat(x, kind)[i] / stat(base, kind)[i], v[reps // 20], v[-reps // 20]


def main(files):
    runs = {os.path.basename(f)[:-5]: load(f) for f in files}
    names = [n for n in runs if n.startswith("base")]
    base, rng = sum((runs[n] for n in names), []), random.Random(0)
    if not base:
        sys.exit("no base*.json given")
    print("| run | part | tokens | tokens per step | vs base (90%) | tok/s | vs base (90%) |\n|---|---|---|---|---|---|---|")
    for name, turns in runs.items():
        al, sp = [], []
        for kind in KINDS:
            a, s, n = stat(turns, kind)
            ra, rs = (ratio(turns, base, kind, i, rng) for i in (0, 1))
            al.append(ra); sp.append(rs)
            print(f"| {name} | {kind} | {n} | {a:.2f} | {ra[0]:.3f} ({ra[1]:.3f}-{ra[2]:.3f}) | {s:.0f} | "
                  f"{rs[0]:.3f} ({rs[1]:.3f}-{rs[2]:.3f}) |")
        if name in names:
            continue
        total = sum(stat(turns, k)[2] for k in KINDS)
        if total < 20000:
            print(f"{name}: only {total} tokens, 20,000 needed: raise SEEDS")
        elif all(r[0] >= 1.03 for r in al) and all(r[0] >= 1 for r in sp):
            sure = all(r[1] > 1 for r in al)
            print(f"{name}: KEEP" + ("" if sure else " by the rule, but a range includes 1.0: repeat with more SEEDS"))
        else:
            print(f"{name}: drop (needs +3% tokens per step on both parts and no loss in tok/s)")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    ranks(*sys.argv[2:4]) if sys.argv[1] == "ranks" else main(sys.argv[1:])
