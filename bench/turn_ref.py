#!/usr/bin/env python3
"""Next-token distributions of follow-up turns (cached prefix + N new tokens), to compare two builds.

  turn_ref.py record  --out REF.json
  turn_ref.py compare --ref REF.json [--out CMP.json]

The other checks do not reach this path: logprob_ref and kl_ref ask for prompt logprobs, which switches MUSE_POV_LAST_ROW off and
the prefix cache with it, and greedy_ref's prompts are too short for pov. Compare a build with itself first (noise floor).
The server needs logprobs: onegpu.sh with VLLM_EXTRA= (empty).
"""
import argparse
import json
import os
import statistics as st
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402


def compare(ref, new):
    """Per new-token count: first-token top-1 agreement, |dlogprob| over the shared top-20, same greedy text."""
    rows = {}
    for key, r in ref.items():
        d, top, text = rows.setdefault(key.rsplit("/", 1)[0], ([], [], []))
        a, b = r["first"], new[key]["first"]
        d += [abs(a[t] - b[t]) for t in a.keys() & b.keys()] or [float("inf")]
        top.append(max(a, key=a.get) == max(b, key=b.get))
        text.append(r["text"] == new[key]["text"])
    return {k: {"mean_abs_dlogprob": st.mean(d), "max_abs_dlogprob": max(d), "top1": st.mean(top), "same_text": st.mean(x)}
            for k, (d, top, x) in rows.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=("record", "compare"))
    ap.add_argument("--ref")
    ap.add_argument("--out", default="turn_ref.json")
    ap.add_argument("--prefixes", default="0,16384,65536")
    ap.add_argument("--new", default="24,64,100,128,129,136,192,228,256,300,700,1500,5000")
    ap.add_argument("--reps", type=int, default=6)
    a = ap.parse_args()
    ids = C.tokenize(C.repo_corpus(seed=7, min_bytes=1_200_000))
    salt = {"cache_salt": C.nonce("turn")}  # a second run on the same server must not find the new tokens in the cache
    data, at = {}, 0
    for p in map(int, a.prefixes.split(",")):
        base = ids[-p:] if p else []
        if p:
            C.completions_once(base, extra=salt)
        for n in map(int, a.new.split(",")):
            for r in range(a.reps):
                if at + n > len(ids) - 65536:
                    at = 0
                out = C.completions_once(base + ids[at:at + n], max_tokens=8, extra={"logprobs": 20, "ignore_eos": True, **salt})
                at += n
                c, u = out["choices"][0], out["usage"]
                cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
                if p and cached < p - 512:
                    print(f"prefix {p} + {n}: only {cached} tokens cached", flush=True)
                data[f"{p}+{n}/{r}"] = {"first": c["logprobs"]["top_logprobs"][0], "text": c["text"]}
    if a.mode == "record":
        C.write_result(a.out, {"turns": data}, a)
        print(f"recorded {len(data)} turns -> {a.out}")
        return
    res = compare(json.load(open(a.ref))["turns"], data)
    C.write_result(a.out, {"compare": res}, a)
    for k, v in res.items():
        print(f"{k:>12}: mean |dlogprob| {v['mean_abs_dlogprob']:.4f}  max {v['max_abs_dlogprob']:.3f}  top-1 {v['top1']:.2f}  "
              f"same text {v['same_text']:.2f}")


if __name__ == "__main__":
    main()
