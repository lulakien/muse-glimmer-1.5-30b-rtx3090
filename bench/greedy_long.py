#!/usr/bin/env python3
"""Greedy decode reference at long context (tests the decode/verify attention path beyond the 2K SWA window).

Prompt = agent_stream's system prompt + a fixed fit_text() repository context of ~N tokens + a task; output is
256 forced greedy tokens with logprobs (thinking off). Unlike greedy_ref.py, compare reports drift only BEFORE the
first divergence (identical prefixes -> pure numeric difference of the decode path) plus the divergence point.

  greedy_long.py record  --out FILE [--contexts 4096,16384] [--n 256]
  greedy_long.py compare --ref FILE --out FILE
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402
import agent_stream as A  # noqa: E402

TASK = ("\n\nTask: pick the most complex function in the repository context above and walk through what it does, "
        "step by step, quoting the relevant lines.\n")


def collect(contexts, n):
    sys_tokens = C.count_tokens(A.SYSTEM)
    rows = []
    for target in contexts:
        built = C.fit_text(target - sys_tokens - 16, suffix=TASK, seed=1000 + target)
        msgs = [{"role": "system", "content": A.SYSTEM}, {"role": "user", "content": built["text"]}]
        res = C.chat_once(msgs, max_tokens=n, temperature=0.0, thinking=False, logprobs=True, top_logprobs=1,
                          extra={"min_tokens": n, "ignore_eos": True}, timeout=3600)
        lp = res.get("logprobs") or []
        rows.append({"id": f"ctx{target}", "prompt_tokens": (res.get("usage") or {}).get("prompt_tokens"),
                     "tokens": [x.get("token") for x in lp], "logprobs": [x.get("logprob") for x in lp]})
        print(f"ctx{target}: prompt={rows[-1]['prompt_tokens']} out={len(lp)}", flush=True)
    return rows


def compare(cur, ref):
    rb = {r["id"]: r for r in ref}
    out = {}
    for r in cur:
        o = rb[r["id"]]
        a, b = r["tokens"], o["tokens"]
        m = min(len(a), len(b))
        f = next((i for i in range(m) if a[i] != b[i]), m)
        d = [abs(r["logprobs"][i] - o["logprobs"][i]) for i in range(f)]
        out[r["id"]] = {"first_divergence": f if f < m else None, "n": m,
                        "pre_div_mean_abs_dlp": sum(d) / max(len(d), 1), "pre_div_max_abs_dlp": max(d) if d else 0.0,
                        "ref_lp_at_div": o["logprobs"][f] if f < m else None,
                        "new_lp_at_div": r["logprobs"][f] if f < m else None,
                        "ref_tok": b[f] if f < m else None, "new_tok": a[f] if f < m else None}
        print(r["id"], json.dumps(out[r["id"]]), flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["record", "compare"])
    ap.add_argument("--contexts", default="4096,16384")
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--ref")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    rows = collect([int(x) for x in args.contexts.split(",")], args.n)
    payload = {"mode": args.mode, "rows": rows}
    if args.mode == "compare":
        payload["comparison"] = compare(rows, json.load(open(args.ref))["rows"])
    with open(args.out, "w") as fh:
        json.dump(payload, fh, indent=1)


if __name__ == "__main__":
    main()
