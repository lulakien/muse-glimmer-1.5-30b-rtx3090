#!/usr/bin/env python3
"""Batch-1 determinism on a running server: (1) teacher-forced prompt logprobs over the fixed corpus, (2) greedy
decode of 256 forced tokens on 5 prompts; each repeated --reps times with a fresh cache_salt (no prefix-cache
hits), one request at a time. Reports exact-match counts (bitwise equal float logprobs).
usage: python3 bench/det_check.py --out results/<label>/det_check.json [--reps 3]"""
import argparse, json, os, sys, uuid
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C
import logprob_ref as L

PROMPTS = [
    "Write a Python function that parses an ISO-8601 duration string and returns total seconds. Include tests.",
    "Explain how a B-tree differs from a binary search tree and why databases prefer it.",
    "Write a short story about a lighthouse keeper who finds a message in a bottle.",
    "Translate to Spanish and explain the grammar: 'If I had known, I would have come earlier.'",
    "List the steps to debug a memory leak in a long-running Node.js service.",
]


def score(text, salt):
    ids = C.tokenize(text)
    ids = ids.get("tokens") if isinstance(ids, dict) else ids
    r = C.post_json("/v1/completions", {"model": C.MODEL, "prompt": ids, "max_tokens": 1, "temperature": 0,
                                         "prompt_logprobs": 1, "cache_salt": salt})
    plp = r["choices"][0]["prompt_logprobs"]
    return [d.get(str(ids[p]), {}).get("logprob") if d else None for p, d in enumerate(plp)]


def decode(prompt, salt, n=256):
    body = {"model": C.MODEL, "messages": [{"role": "user", "content": prompt}], "max_tokens": n, "temperature": 0,
            "logprobs": True, "top_logprobs": 1, "min_tokens": n, "ignore_eos": True, "cache_salt": salt,
            "chat_template_kwargs": {"reasoning_effort": "low"}}
    r = C.post_json("/v1/chat/completions", body)
    lp = r["choices"][0]["logprobs"]["content"]
    return [x["token"] for x in lp], [x["logprob"] for x in lp]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--only", default="", help="comma-separated corpus names (prefill only)")
    ap.add_argument("--no-decode", action="store_true")
    a = ap.parse_args()
    res = {"prefill": {}, "decode": {}}
    for name, text in L.corpus().items():
        if a.only and name not in a.only.split(","):
            continue
        runs = [score(text, uuid.uuid4().hex) for _ in range(a.reps)]
        n = len(runs[0])
        exact = sum(all(r[i] == runs[0][i] for r in runs[1:]) for i in range(n))
        bad = [i for i in range(n) if any(r[i] != runs[0][i] for r in runs[1:])]
        res["prefill"][name] = {"positions": n, "exact": exact, "first_diff": bad[0] if bad else None,
                                "diff_positions_head": bad[:30]}
        print(f"prefill {name:12s} {exact}/{n} positions bitwise equal over {a.reps} runs; first diff "
              f"{bad[0] if bad else None}, head {bad[:12]}", flush=True)
    for i, p in enumerate([] if a.no_decode else PROMPTS):
        runs = [decode(p, uuid.uuid4().hex) for _ in range(a.reps)]
        toks_eq = all(r[0] == runs[0][0] for r in runs[1:])
        first = min([next((j for j, (x, y) in enumerate(zip(r[0], runs[0][0])) if x != y), len(r[0]))
                     for r in runs[1:]])
        lp_exact = sum(all(r[1][j] == runs[0][1][j] for r in runs[1:]) for j in range(len(runs[0][1])))
        res["decode"][f"p{i}"] = {"tokens_equal": toks_eq, "first_token_divergence": first,
                                 "logprobs_exact": lp_exact, "n": len(runs[0][1])}
        print(f"decode p{i}: tokens equal {toks_eq} (first divergence at {first}), "
              f"logprobs bitwise {lp_exact}/{len(runs[0][1])}", flush=True)
    tot_p = sum(v["positions"] for v in res["prefill"].values()); ex_p = sum(v["exact"] for v in res["prefill"].values())
    tot_d = sum(v["n"] for v in res["decode"].values()) or 1; ex_d = sum(v["logprobs_exact"] for v in res["decode"].values())
    res["summary"] = {"prefill_exact": ex_p, "prefill_positions": tot_p, "decode_exact": ex_d, "decode_tokens": tot_d,
                      "decode_sequences_equal": sum(v["tokens_equal"] for v in res["decode"].values())}
    print(json.dumps(res["summary"]))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
