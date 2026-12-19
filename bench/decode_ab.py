#!/usr/bin/env python3
"""Short-context decode A/B: 2 prompts x {1,4} streams x {greedy,sampled}.

Modelled on the reference recipe's ab_spec.py, but every section is also given
its spec-decode acceptance from /metrics deltas, so MTP off / 1 / 3 (or any
server config) can be compared by passing a different --label.

  * prose prompt: a GPU-history essay; code prompt: an LRU cache + pytest tests
  * 512 tokens, forced (min_tokens == max_tokens, ignore_eos), thinking off
  * greedy = temperature 0; sampled = temp .7 / top_p .8 / top_k 20 / presence 1.5
  * each stream starts with a unique nonce, so the prefix cache never helps
  * decode tok/s = (completion_tokens - 1) / (last - first token chunk)
  * C4 aggregate = all four streams' tokens / batch wall time (a different
    denominator from single-stream decode tok/s; never compare the two)

  decode_ab.py [--label LABEL] [--tokens 512] [--reps 3] [--c4-reps 1]
               [--warmup 1] [--out FILE]
"""
import argparse
import json
import os
import statistics
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

PROSE = ("Write a detailed, multi-section technical essay (at least 1500 words) on the history of "
         "the GPU, from fixed-function graphics pipelines to modern AI accelerators. Use headings.")
CODE = ("Write a Python LRU cache class (O(1) get and put, using a dict plus a doubly linked list) "
        "with type hints and docstrings, then a set of pytest unit tests for it.")
PROMPTS = {"prose": PROSE, "code": CODE}


def one(prompt, mode, args, suffix="", metrics=True):
    body = C.SAMPLED if mode == "sampled" else C.GREEDY
    before = C.metrics_snapshot() if metrics else None
    res = C.stream_chat(
        [{"role": "user", "content": C.nonce("ab") + prompt + suffix}],
        max_tokens=args.tokens, min_tokens=args.tokens, ignore_eos=True,
        thinking=False, timeout=3600, **body)
    after = C.metrics_snapshot() if metrics else None
    spec = C.MetricsDelta(before, after).spec_decode() if metrics else {}
    usage = res.get("usage") or {}
    row = {
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens") or res.get("n_output_tokens"),
        "ttft_s": res.get("ttft_s"),
        "wall_s": res.get("wall_s"),
        "decode_tok_s": res.get("decode_tok_s"),
        "finish_reason": res.get("finish_reason"),
        "accept_len": spec.get("mean_acceptance_length"),
        "accept_rate": spec.get("accept_rate"),
        "accepted_per_pos": spec.get("accepted_per_pos"),
        "forced_ok": (usage.get("completion_tokens") == args.tokens
                      and res.get("finish_reason") == "length"),
        "chunk": C.chunk_stats(res),
    }
    return row


def median(values):
    vals = [v for v in values if isinstance(v, (int, float))]
    return statistics.median(vals) if vals else None


def summarise_c1(rows):
    keys = ("decode_tok_s", "ttft_s", "wall_s", "accept_len", "accept_rate",
            "prompt_tokens", "completion_tokens")
    out = {"runs": rows, "n": len(rows)}
    for key in keys:
        vals = [r[key] for r in rows if isinstance(r.get(key), (int, float))]
        if vals:
            out[key] = {"median": statistics.median(vals), "min": min(vals),
                        "max": max(vals)}
    out["forced_ok"] = all(r.get("forced_ok") for r in rows)
    return out


def c1(prompt, mode, args):
    rows = [one(prompt, mode, args) for _ in range(args.reps)]
    out = summarise_c1(rows)
    out["mode"] = mode
    return out


def c4(prompt, mode, args):
    rows = [None] * 4
    errors = []

    def run(i):
        try:
            rows[i] = one(prompt, mode, args, suffix=f" (Variant {i})", metrics=False)
        except Exception as exc:  # keep the other streams' numbers
            errors.append(repr(exc))
            rows[i] = {"error": repr(exc)[:300]}

    before = C.metrics_snapshot()
    t0 = time.perf_counter()
    threads = [threading.Thread(target=run, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    wall = time.perf_counter() - t0
    after = C.metrics_snapshot()
    spec = C.MetricsDelta(before, after).spec_decode()
    ok = [r for r in rows if r and "error" not in r]
    tokens = sum(int(r.get("completion_tokens") or 0) for r in ok)
    decode = [r.get("decode_tok_s") for r in ok if r.get("decode_tok_s")]
    ttft = [r.get("ttft_s") for r in ok if r.get("ttft_s")]
    return {
        "mode": mode, "wall_s": wall, "tokens": tokens,
        "aggregate_tok_s": tokens / wall if wall else None,
        "decode_tok_s": median(decode),
        "per_stream_decode_tok_s": [round(x, 2) for x in decode],
        "ttft_s": median(ttft),
        "ttft_per_stream_s": [round(x, 3) for x in ttft],
        "accept_len": spec.get("mean_acceptance_length"),
        "accept_rate": spec.get("accept_rate"),
        "accepted_per_pos": spec.get("accepted_per_pos"),
        "forced_ok": bool(ok) and all(r.get("forced_ok") for r in ok),
        "errors": errors,
        "runs": rows,
    }


def warmup(args):
    if args.warmup <= 0:
        return
    small = argparse.Namespace(**vars(args))
    small.tokens = min(16, args.tokens)
    for mode in ("greedy", "sampled"):
        one("Reply with one short sentence about caching.", mode, small)
    # batched sampling warms the sampled + 4-stream kernels together
    args4 = argparse.Namespace(**vars(args))
    args4.tokens = min(8, args.tokens)
    c4("Reply with one short sentence about caching.", "sampled", args4)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--label", default=os.environ.get("LABEL", "decode_ab"))
    ap.add_argument("--tokens", type=int, default=512)
    ap.add_argument("--reps", type=int, default=3, help="C1 repeats per section")
    ap.add_argument("--c4-reps", type=int, default=1, help="C4 batches per section")
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "decode_ab.json"))
    args = ap.parse_args()

    out = {"label": args.label, "tokens": args.tokens, "sections": {}}
    print("warmup...", flush=True)
    warmup(args)
    for name in PROMPTS:
        for mode in ("greedy", "sampled"):
            key = f"{name}_c1_{mode}"
            out["sections"][key] = c1(PROMPTS[name], mode, args)
            print(key, {k: v for k, v in out["sections"][key].items()
                        if k not in ("runs", "accepted_per_pos")}, flush=True)
            key = f"{name}_c4_{mode}"
            out["sections"][key] = c4(PROMPTS[name], mode, args)
            print(key, {k: v for k, v in out["sections"][key].items()
                        if k not in ("runs", "ttft_per_stream_s", "accepted_per_pos")},
                  flush=True)
    C.write_result(args.out, out, args)
    print("wrote", args.out, flush=True)


if __name__ == "__main__":
    main()
