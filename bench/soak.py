#!/usr/bin/env python3
"""Soak test: S concurrent agent sessions, each growing its own context turn by turn (tool-result-sized appends,
forced-length answers, thinking off), restarting when the context passes --max-ctx. Runs for --minutes.
Per turn it logs: session, context tokens, TTFT, prefix-hit tokens, decode tok/s, errors. Summary: turns, errors,
TTFT/decode percentiles by context bucket, first-vs-last-quarter decode drift (slowdown or leak symptoms).

usage: soak.py [--sessions 2] [--minutes 20] [--start-ctx 20000] [--max-ctx 200000] [--out soak.json]
"""
import argparse
import json
import os
import random
import statistics as st
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402


def session(idx, a, deadline, log, lock):
    rng = random.Random(idx)
    corpus = C.repo_corpus(seed=100 + idx)
    while time.time() < deadline:
        pos = 0
        start = C.fit_text(a.start_ctx, prefix=f"{C.nonce(f's{idx}')}You are a coding agent. Repository:\n",
                           corpus=corpus)
        msgs = [{"role": "user", "content": start["text"] + "\nList the main modules."}]
        ctx = start["tokens"]
        pos = len(start["text"])
        while time.time() < deadline and ctx < a.max_ctx:
            t0 = time.time()
            try:
                r = C.stream_chat(msgs, max_tokens=a.answer, min_tokens=a.answer, ignore_eos=True)
                err = None
            except Exception as exc:
                r, err = {}, repr(exc)
            u = r.get("usage") or {}
            hits = ((u.get("prompt_tokens_details") or {}).get("cached_tokens"))
            rec = {"t": round(t0, 1), "session": idx, "ctx": u.get("prompt_tokens", ctx), "ttft_s": r.get("ttft_s"),
                   "decode_tok_s": r.get("decode_tok_s"), "cached": hits, "error": err}
            with lock:
                log.append(rec)
            print(json.dumps(rec), flush=True)
            if err:
                time.sleep(5)
                break
            add = rng.randint(1000, 3000) * 4  # ~1-3K tokens of "tool output"
            chunk = corpus[pos % len(corpus): pos % len(corpus) + add]
            pos += add
            msgs += [{"role": "assistant", "content": r.get("text") or "ok"},
                     {"role": "user", "content": f"Tool output:\n{chunk}\nContinue."}]
            ctx = (u.get("prompt_tokens") or ctx) + a.answer + add // 4


def pct(v, p):
    v = sorted(x for x in v if x is not None)
    return v[min(len(v) - 1, int(p * (len(v) - 1)))] if v else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sessions", type=int, default=2)
    ap.add_argument("--minutes", type=float, default=20)
    ap.add_argument("--start-ctx", type=int, default=20000)
    ap.add_argument("--max-ctx", type=int, default=200000)
    ap.add_argument("--answer", type=int, default=300)
    ap.add_argument("--out", default="soak.json")
    a = ap.parse_args()
    deadline = time.time() + a.minutes * 60
    log, lock = [], threading.Lock()
    th = [threading.Thread(target=session, args=(i, a, deadline, log, lock)) for i in range(a.sessions)]
    for t in th:
        t.start()
    for t in th:
        t.join()
    ok = [r for r in log if not r["error"]]
    q = max(1, len(ok) // 4)
    buckets = {}
    for r in ok:
        b = f"{(r['ctx'] or 0) // 50000 * 50}K"
        buckets.setdefault(b, []).append(r)
    summary = {"turns": len(log), "errors": len(log) - len(ok),
               "decode_first_quarter_p50": pct([r["decode_tok_s"] for r in ok[:q]], .5),
               "decode_last_quarter_p50": pct([r["decode_tok_s"] for r in ok[-q:]], .5),
               "by_ctx": {b: {"n": len(v), "ttft_p50": pct([r["ttft_s"] for r in v], .5),
                              "ttft_p90": pct([r["ttft_s"] for r in v], .9),
                              "decode_p50": pct([r["decode_tok_s"] for r in v], .5),
                              "cached_frac_p50": pct([(r["cached"] or 0) / max(1, r["ctx"] or 1) for r in v], .5)}
                          for b, v in sorted(buckets.items(), key=lambda kv: int(kv[0][:-1]))},
               "gpu_mem_end": C.gpu_memory()}
    C.write_result(a.out, {"summary": summary, "turns": log}, a)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
