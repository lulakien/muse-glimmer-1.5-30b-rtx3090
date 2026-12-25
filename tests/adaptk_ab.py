#!/usr/bin/env python3
"""[adaptk] Auto draft length against fixed ones inside ONE boot (the server re-reads MUSE_ADAPTK_MODEFILE every step).

usage: adaptk_ab.py --modefile ~/.cache/muse-glimmer/adaptk_mode --out DIR [--reps 2] [--modes auto,11/7,15/3,7/3]
       adaptk_ab.py --summary DIR
"11/7" = 11 drafts for one stream and 7 for more: today's 10/7 schedule with the drafter width on (K = 10 and 11 cost the
same per step). The default modes cover K = 7, 11, 15 at 1 stream and 3, 7 at several. Each repeat runs every mode (rotated order): decode_ab (1 and 4 streams), five mixed streams,
agent_replay (1 and 3 agents). ~3.5 min per mode and repeat, ~28 min with the defaults. Then greedy_ref once: recorded at
11/7, compared at 11/7 (noise floor) and auto.
"""
import argparse
import glob
import json
import math
import os
import statistics as st
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
BENCH = os.environ.get("BENCH", os.path.join(HERE, "..", "bench"))
STATIC = "11/7"


def five(C):
    """5 streams, 2 prose + 3 code, 384 forced tokens each: all tokens / wall."""
    from decode_ab import CODE, PROSE
    res = [None] * 5

    def run(i):
        res[i] = C.stream_chat([{"role": "user", "content": C.nonce("five") + (PROSE if i < 2 else CODE) + f" (Variant {i})"}],
                               max_tokens=384, min_tokens=384, ignore_eos=True, temperature=0.0, thinking=False)

    t0 = time.perf_counter()
    th = [threading.Thread(target=run, args=(i,)) for i in range(5)]
    [t.start() for t in th]
    [t.join() for t in th]
    return {"tok_s": 5 * 384 / (time.perf_counter() - t0), "ok": all(res)}


def metrics(d):
    """{name: (class, tok/s)} of one mode and repeat"""
    out = {}
    dec = json.load(open(os.path.join(d, "decode.json")))["sections"]
    for name, s in dec.items():
        one = "_c1_" in name
        if s.get("errors") or not s["forced_ok"]:
            raise SystemExit(f"{d}: {name} has failed or short streams; rerun this repeat")
        out[name] = ("1 stream" if one else "several", s["decode_tok_s"]["median"] if one else s["aggregate_tok_s"])
    mixed = json.load(open(os.path.join(d, "five.json")))
    if not mixed["ok"]:
        raise SystemExit(f"{d}: a stream of the five failed; rerun this repeat")
    out["five_mixed"] = ("several", mixed["tok_s"])
    rep = json.load(open(os.path.join(d, "replay.json")))
    for key, cls in (("solo", "1 stream"), ("three_agents", "several")):
        for kind in ("reasoning", "call"):  # decode only: TTFT does not depend on K
            if kind in rep[key]:
                out[f"replay_{key}_{kind}"] = (cls, rep[key][kind]["tok_s"])
    return out


def summary(root):
    data = {}  # mode -> metric -> [values]
    cls = {}
    for d in sorted(glob.glob(os.path.join(root, "rep*_*"))):
        mode = os.path.basename(d).split("_", 1)[1].replace("-", "/")
        for name, (c, v) in metrics(d).items():
            data.setdefault(mode, {}).setdefault(name, []).append(v)
            cls[name] = c
    modes = list(data)
    print("median tok/s over repeats (largest spread between repeats of one mode)\n" + " " * 32 + "".join(f"{m:>9s}" for m in modes))
    score = {}
    for name in sorted(cls, key=lambda x: (cls[x], x)):
        med = {m: st.median(data[m][name]) for m in modes}
        spread = max((max(v) - min(v)) / st.median(v) for v in (data[m][name] for m in modes))
        print(f"{cls[name]:9s} {name:22s}" + "".join(f"{med[m]:9.1f}" for m in modes) + f"   ({100 * spread:.0f}%)")
        for m in modes:
            score.setdefault((cls[name], m), []).append(med[m] / med[STATIC])
    verdict = {}
    for c in ("1 stream", "several"):
        g = {m: math.exp(st.mean(math.log(x) for x in score[c, m])) for m in modes}
        best = max((m for m in modes if m != "auto"), key=g.get)
        verdict[c] = g["auto"] / g[best]
        print(f"{c}: geometric mean against {STATIC}: " + "  ".join(f"{m} {g[m]:.3f}" for m in modes)
              + f"  -> auto is {100 * verdict[c] - 100:+.1f}% against the best fixed one ({best})")
    ok = max(verdict.values()) > 1.02 and min(verdict.values()) > 0.98
    print("VERDICT:", "auto beats the best fixed draft length" if ok else
          f"auto does not beat the best fixed draft length by 2% -> keep a static schedule ({STATIC}, or the better one above)")
    for f in sorted(glob.glob(os.path.join(root, "greedy_cmp_*.json"))):
        o = json.load(open(f))["comparison"]["overall"]
        print(os.path.basename(f), f"identical prompts {o['identical_prompts']}/{o['prompts']}, mean |dlogprob| {o['mean_abs_dlogprob']}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--summary", metavar="DIR")
    ap.add_argument("--modefile")
    ap.add_argument("--out")
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--modes", default="auto,11/7,15/3,7/3")
    a = ap.parse_args()
    if a.summary:
        return summary(a.summary)
    if not a.modefile or not a.out:
        ap.error("--modefile and --out are needed")
    modes = a.modes.split(",")
    if "auto" not in modes or STATIC not in modes:
        ap.error(f"--modes needs auto and {STATIC}")
    sys.path.insert(0, BENCH)
    import common as C

    def set_mode(m):
        with open(a.modefile, "w") as fh:
            fh.write(m)

    def bench(script, *args, log):
        with open(log, "w") as fh:
            subprocess.run([sys.executable, os.path.join(BENCH, script), *args], check=True, stdout=fh, stderr=subprocess.STDOUT)

    for r in range(a.reps):
        for m in modes[r % len(modes):] + modes[:r % len(modes)]:
            d = os.path.join(a.out, f"rep{r}_{m.replace('/', '-')}")
            os.makedirs(d, exist_ok=True)
            print(time.strftime("%T"), "repeat", r, "mode", m, flush=True)
            set_mode(m)
            bench("decode_ab.py", "--label", m, "--out", f"{d}/decode.json", log=f"{d}/decode.log")
            C.write_result(f"{d}/five.json", five(C))
            bench("agent_replay.py", "--out", f"{d}/replay.json", log=f"{d}/replay.log")
    set_mode(STATIC)
    bench("greedy_ref.py", "record", "--out", f"{a.out}/greedy.json", log=f"{a.out}/greedy.log")
    for m in (STATIC, "auto"):
        set_mode(m)
        tag = m.replace("/", "-")
        bench("greedy_ref.py", "compare", "--ref", f"{a.out}/greedy.json", "--out", f"{a.out}/greedy_cmp_{tag}.json",
              log=f"{a.out}/greedy_cmp_{tag}.log")
    summary(a.out)


if __name__ == "__main__":
    main()
