#!/usr/bin/env python3
"""Speculative-decoding acceptance on the prompt sets of the DFlash2 model card (SpecForge-style tasks).

For each set (bench/data/<set>.jsonl: MT-Bench first turns, HumanEval, GSM8K, MBPP) the first N prompts are
sent as chat requests at a fixed concurrency. AL = 1 + accepted / drafts from the server's /metrics delta over
the set, i.e. output tokens per verification step pooled over all calls (the model card's definition);
also per-position acceptance and aggregate output tok/s.
Thinking is on by default, like the model card; --no-thinking turns it off (what decode_ab.py uses).

usage: spec_al_bench.py [--sets mtbench,humaneval,gsm8k,mbpp] [--n 40] [--concurrency 8] [--max-tokens 2048]
                        [--temperature 0] [--no-thinking] --out FILE
"""
import argparse
import concurrent.futures as cf
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


def run_set(name, n, conc, max_tokens, temperature, thinking):
    with open(os.path.join(DATA, name + ".jsonl")) as fh:
        prompts = [json.loads(line)["prompt"] for line in fh][:n]
    extra = {"top_p": 0.95, "top_k": 20} if temperature > 0 else None

    def one(p):
        r = C.chat_once([{"role": "user", "content": p}], max_tokens=max_tokens, temperature=temperature,
                        thinking=thinking, extra=extra)
        return r["usage"].get("completion_tokens", 0), r["finish_reason"]

    before = C.metrics_snapshot()
    t0 = time.time()
    with cf.ThreadPoolExecutor(conc) as ex:
        res = list(ex.map(one, prompts))
    wall = time.time() - t0
    spec = C.metrics_block(before, C.metrics_snapshot())["spec_decode"]
    toks = sum(t for t, _ in res)
    return {"set": name, "calls": len(res), "completion_tokens": toks, "wall_s": wall,
            "aggregate_tok_s": toks / wall, "truncated": sum(f == "length" for _, f in res),
            "mean_acceptance_length": spec["mean_acceptance_length"],
            "per_pos_accept_rate": spec["per_pos_accept_rate"], "drafts": spec["drafts"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", default="mtbench,humaneval,gsm8k,mbpp")
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--no-thinking", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = []
    for name in a.sets.split(","):
        r = run_set(name, a.n, a.concurrency, a.max_tokens, a.temperature, not a.no_thinking)
        rows.append(r)
        pos = " / ".join(f"{v:.2f}" for v in (r["per_pos_accept_rate"] or {}).values())
        print(f"{name:10s} calls {r['calls']:3d}  AL {r['mean_acceptance_length'] or 0:.2f}  "
              f"agg {r['aggregate_tok_s']:.0f} tok/s  truncated {r['truncated']}  pos {pos}", flush=True)
    drafts = sum(r["drafts"] or 0 for r in rows)
    pooled = (sum((r["mean_acceptance_length"] - 1) * r["drafts"] for r in rows if r["drafts"]) / drafts + 1
              if drafts else None)
    print(f"pooled AL {pooled:.2f}" if pooled else "no speculative drafts recorded")
    with open(a.out, "w") as fh:
        json.dump({"args": vars(a), "sets": rows, "pooled_al": pooled}, fh, indent=1)


if __name__ == "__main__":
    main()
