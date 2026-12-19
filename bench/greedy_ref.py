#!/usr/bin/env python3
"""Greedy token/logprob reference for config comparisons (MTP off/1/3, KV dtype, patches).

Eight fixed prompts cover code, math, prose, JSON and tool-shaped output. Both
modes use chat completions with logprobs=True, top_logprobs=1, temperature 0,
thinking off, and N forced tokens (min_tokens = max_tokens, ignore_eos), then
record the emitted token strings and their logprobs.

  greedy_ref.py record  [--out results/greedy_ref_baseline.json] [--n 256]
  greedy_ref.py compare --ref BASELINE.json [--out results/greedy_ref_compare.json] [--n 256]

compare reports exact-match rate per prompt, the first divergence index, and
mean |logprob diff| over the common prefix.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

PROMPTS = [
    ("merge_lists", "code",
     "Write a Python function merge_sorted(a, b) that merges two sorted lists, with a docstring and three pytest tests."),
    ("lru_cache", "code",
     "Implement an LRU cache in Python with O(1) get and put using a dict and a doubly linked list, plus docstrings."),
    ("pipe_problem", "math",
     "A tank is filled by two pipes: the first in 6 hours, the second in 3 hours. How long with both open? Show the steps."),
    ("lighthouse", "prose",
     "Write a short story about a lighthouse keeper who finds a message in a bottle during a winter storm."),
    ("order_json", "json",
     'Return a JSON object for a shipped order with keys "order_id", "items", "carrier" and "total". Output JSON only.'),
    ("weather_call", "tool",
     "You have a tool get_weather(city, unit). The user asks for the weather in Tokyo in celsius. "
     "Output only the JSON arguments you would pass."),
    ("top_customers", "sql",
     "Write a SQL query returning the top 10 customers by total order value in 2025, with customer name and total."),
    ("tcp_explain", "prose",
     "Explain TCP congestion control: slow start, congestion avoidance, fast retransmit and fast recovery."),
]


def collect(n):
    out = []
    for pid, category, prompt in PROMPTS:
        res = C.chat_once(
            [{"role": "user", "content": prompt}], max_tokens=n, temperature=0.0,
            thinking=False, logprobs=True, top_logprobs=1,
            extra={"min_tokens": n, "ignore_eos": True}, timeout=1800)
        lp = res.get("logprobs")
        if not lp:
            raise SystemExit(f"prompt {pid}: server returned no chat logprobs; "
                             "greedy_ref needs logprobs support")
        tokens = [x.get("token") for x in lp]
        logprobs = [x.get("logprob") for x in lp]
        top1 = []
        for x in lp:
            tops = x.get("top_logprobs") or []
            top1.append(tops[0].get("token") if tops else None)
        row = {"id": pid, "category": category, "prompt": prompt,
               "tokens": tokens, "logprobs": logprobs, "top1": top1,
               "completion_tokens": (res.get("usage") or {}).get("completion_tokens"),
               "finish_reason": res.get("finish_reason"),
               "forced_ok": ((res.get("usage") or {}).get("completion_tokens") == n
                             and res.get("finish_reason") == "length")}
        out.append(row)
        print(f"{pid}: {len(tokens)} tokens forced={row['forced_ok']}", flush=True)
    return out


def compare(cur, ref):
    ref_list = ref if isinstance(ref, list) else ref.get("prompts", [])
    ref_by_id = {r["id"]: r for r in ref_list}
    prompts = {}
    total_positions = total_match = total_abs = total_common = 0
    for row in cur:
        rid = row["id"]
        old = ref_by_id.get(rid)
        if not old:
            prompts[rid] = {"error": "missing in reference"}
            continue
        a, b = row["tokens"], old.get("tokens", [])
        common = min(len(a), len(b))
        matches = sum(1 for i in range(common) if a[i] == b[i])
        first = next((i for i in range(common) if a[i] != b[i]), None)
        if first is None and len(a) != len(b):
            first = common
        diffs = [abs(row["logprobs"][i] - old["logprobs"][i]) for i in range(common)
                 if isinstance(row["logprobs"][i], (int, float))
                 and isinstance(old["logprobs"][i], (int, float))]
        prompts[rid] = {
            "category": row["category"],
            "identical": len(a) == len(b) and matches == common,
            "exact_match_rate": (matches / common) if common else None,
            "n": len(a), "ref_n": len(b),
            "first_divergence": first,
            "mean_abs_dlogprob_common": (sum(diffs) / len(diffs)) if diffs else None,
            "diverged_tokens": ([{"i": i, "new": a[i], "ref": b[i]}
                                 for i in range(common) if a[i] != b[i]][:5]),
        }
        total_positions += common
        total_match += matches
        total_abs += sum(diffs)
        total_common += len(diffs)
    overall = {
        "tokens_compared": total_positions,
        "exact_match_rate": (total_match / total_positions) if total_positions else None,
        "mean_abs_dlogprob": (total_abs / total_common) if total_common else None,
        "identical_prompts": sum(1 for p in prompts.values() if p.get("identical")),
        "prompts": len(cur),
    }
    return {"overall": overall, "prompts": prompts}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=("record", "compare"))
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--ref", default=os.path.join(ROOT, "results", "greedy_ref_baseline.json"))
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    if args.mode == "compare" and not os.path.exists(args.ref):
        raise SystemExit(f"reference not found: {args.ref} (run `greedy_ref.py record` first)")
    cur = collect(args.n)
    payload = {"mode": args.mode, "n": args.n, "prompts": cur}
    if args.mode == "record":
        out = args.out or os.path.join(ROOT, "results", "greedy_ref_baseline.json")
        C.write_result(out, payload, args)
        print("wrote baseline", out, flush=True)
        return
    ref = json.load(open(args.ref))
    payload["ref"] = args.ref
    payload["comparison"] = compare(cur, ref)
    out = args.out or os.path.join(ROOT, "results", "greedy_ref_compare.json")
    C.write_result(out, payload, args)
    print(json.dumps(payload["comparison"]["overall"]), flush=True)
    print("wrote", out, flush=True)


if __name__ == "__main__":
    main()
