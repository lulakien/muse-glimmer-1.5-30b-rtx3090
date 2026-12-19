#!/usr/bin/env python3
"""Concurrency and interference on one server.

  levels  N = 1,2,4,8 concurrent code streams (unique nonce, 256 forced tokens, greedy, thinking off):
          aggregate tok/s (all tokens / batch wall), per-stream decode tok/s, TTFT, errors.
  join    a first agent decodes 1024 tokens; after 2 s a second agent sends a cold LONG prompt (--join-tokens,
          default 150K). Reports the first agent's decode tok/s before / during / after the newcomer's prefill,
          its max inter-chunk stall, the newcomer's TTFT, and GPU memory peak (nvidia-smi before/after).

usage: concurrency.py [--levels 1,2,4,8] [--join-tokens 150000] [--out FILE]
"""
import argparse
import os
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

CODE = "Implement an LRU cache in Python with O(1) get and put using a dict and a doubly linked list, plus pytest tests."


def one(tokens, prompt=None, results=None, idx=0, max_tokens=256):
    msgs = [{"role": "user", "content": f"[{C.nonce('c')}] " + (prompt or CODE)}]
    try:
        r = C.stream_chat(msgs, max_tokens=max_tokens, min_tokens=max_tokens, ignore_eos=True)
        r.pop("text", None); r.pop("reasoning", None)
    except Exception as exc:  # recorded, not raised: a level with errors is a finding
        r = {"error": repr(exc)}
    if results is not None:
        results[idx] = r
    return r


def level(n):
    res = [None] * n
    th = [threading.Thread(target=one, args=(256, None, res, i)) for i in range(n)]
    t0 = time.time()
    for t in th:
        t.start()
    for t in th:
        t.join()
    wall = time.time() - t0
    ok = [r for r in res if r and "error" not in r]
    toks = sum(r["n_output_tokens"] for r in ok)
    return {"n": n, "wall_s": wall, "aggregate_tok_s": toks / wall, "errors": n - len(ok),
            "per_stream_decode": [round(r["decode_tok_s"] or 0, 1) for r in ok],
            "ttft_s": [round(r["ttft_s"], 3) for r in ok]}


def join(join_tokens):
    filler = C.fit_text(join_tokens, prefix=f"[{C.nonce('j')}] Read this repository, then list its modules.\n")
    first = {}
    t_start = time.perf_counter()
    th = threading.Thread(target=lambda: first.update(one(1024, max_tokens=1024)))
    th.start()
    time.sleep(2.0)
    mem0 = C.gpu_memory()
    t_join = time.perf_counter()
    second = one(64, prompt=filler["text"], max_tokens=64)
    t_join_done = t_join + (second.get("ttft_s") or 0)
    th.join()
    mem1 = C.gpu_memory()
    ch = first.get("chunks") or []
    # chunk timestamps are time.perf_counter() values in common.py. Streamed chunks carry several tokens with
    # speculative decoding and no per-chunk token count, so tokens per chunk = completion_tokens / chunks.
    tpc = (first.get("n_output_tokens") or 0) / max(1, len(ch))

    def rate(lo, hi):
        sel = [c for c in ch if lo <= c["t"] < hi]
        if len(sel) < 2:
            return None
        return (len(sel) - 1) * tpc / (sel[-1]["t"] - sel[0]["t"])
    gaps = [b["t"] - a["t"] for a, b in zip(ch, ch[1:])]
    return {"join_tokens": filler["tokens"], "newcomer_ttft_s": second.get("ttft_s"),
            "newcomer_error": second.get("error"),
            "first_decode_before": rate(t_start, t_join), "first_decode_during": rate(t_join, t_join_done),
            "first_decode_after": rate(t_join_done, 1e18), "first_max_stall_s": max(gaps) if gaps else None,
            "first_total_decode": first.get("decode_tok_s"), "gpu_mem_before": mem0, "gpu_mem_after": mem1}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--levels", default="1,2,4,8")
    ap.add_argument("--join-tokens", type=int, default=150000)
    ap.add_argument("--out", default="concurrency.json")
    a = ap.parse_args()
    one(32)  # warm-up
    out = {"levels": [], "join": None}
    for n in map(int, a.levels.split(",")):
        r = level(n)
        out["levels"].append(r)
        print(f"N={n}: aggregate {r['aggregate_tok_s']:.0f} tok/s, per-stream {r['per_stream_decode']}, "
              f"errors {r['errors']}", flush=True)
    if a.join_tokens:
        out["join"] = j = join(a.join_tokens)
        print(f"join {j['join_tokens']} tok: newcomer TTFT {j['newcomer_ttft_s']}, first agent decode "
              f"before/during/after {j['first_decode_before']}/{j['first_decode_during']}/{j['first_decode_after']}, "
              f"max stall {j['first_max_stall_s']}", flush=True)
    C.write_result(a.out, out, a)


if __name__ == "__main__":
    main()
