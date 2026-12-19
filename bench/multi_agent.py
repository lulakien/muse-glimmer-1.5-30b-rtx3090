#!/usr/bin/env python3
"""Several coding agents on one server at the same time (agentic pattern: a 64K start, then growing turns).

Each agent gets its own synthetic repository haystack (needle.py's builder) with 3 distinct vault codes, built
before the clock starts. Agents start staggered (largest first). Per agent:
  turn 1   cold prompt = haystack + "what are the three codes?" (greedy, up to 1024 tokens): TTFT, recall k/3
  turn 2+  warm follow-ups on the same conversation: a new --grow-tokens "tool result" (fresh repository text) plus a
           coding task, forced --turn-tokens output tokens: TTFT (= prefill of the new tokens), decode tok/s
A monitor polls /metrics every 2 s: KV-cache usage, running / waiting requests, preemptions.

  multi_agent.py --agents 64000,64000,64000,64000,64000 [--stagger 3] [--turns 4] [--grow-tokens 8000] --out FILE
"""
import argparse
import json
import os
import random
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402
import needle as N  # noqa: E402

FOLLOW = [
    "Write a Python function `check_code(s)` that validates the code format (adjective-noun-4 digits) with a regex, "
    "plus three pytest tests that use the codes you found. Output only code.",
    "Based on the same repository, propose the first three edits for adding a retry timeout to the storage layer. "
    "Give file paths and one-line reasons.",
    "Summarize the main modules of the repository above in a short bullet list, then name the three files you would "
    "open first and why.",
]


def gauge(snap, name_exact):
    """Sum of one exact metric name over its label sets (substring matching would also pick up _created timestamps
    and histogram buckets such as vllm:request_num_preemptions_bucket)."""
    vals = [v for (name, _), v in snap.series.items() if name == name_exact]
    return sum(vals) if vals else None


def monitor(stop, timeline, t0):
    while not stop.is_set():
        try:
            s = C.metrics_snapshot()
            timeline.append({"t": round(time.time() - t0, 1),
                             "kv_usage": gauge(s, "vllm:kv_cache_usage_perc"),
                             "running": gauge(s, "vllm:num_requests_running"),
                             "waiting": gauge(s, "vllm:num_requests_waiting"),
                             "preemptions": gauge(s, "vllm:num_preemptions_total")})
        except Exception as exc:  # keep polling
            timeline.append({"t": round(time.time() - t0, 1), "error": repr(exc)})
        stop.wait(2.0)


def agent(idx, text, codes, grow, args, t0, out):
    rec = {"idx": idx, "start_s": round(time.time() - t0, 1), "turns": []}
    msgs = [{"role": "user", "content": text}]
    try:
        r = C.stream_chat(msgs, max_tokens=1024, ignore_eos=False, temperature=0.0, thinking=False, timeout=7200)
        ans = (r.get("text") or r.get("reasoning") or "").strip()
        found = [n for n in N.NAMES if codes[n].lower() in ans.lower()]
        u = r.get("usage") or {}
        rec["turns"].append({"turn": 1, "at_s": round(time.time() - t0, 1), "prompt_tokens": u.get("prompt_tokens"),
                             "ttft_s": r.get("ttft_s"), "decode_tok_s": r.get("decode_tok_s"),
                             "recall": f"{len(found)}/3", "answer": ans[:200]})
        print(f"[agent {idx}] turn 1: prompt={u.get('prompt_tokens')} ttft={r.get('ttft_s'):.1f}s "
              f"recall={len(found)}/3 at t={time.time() - t0:.0f}s", flush=True)
        msgs.append({"role": "assistant", "content": ans})
        for k in range(args.turns):
            task = FOLLOW[k % len(FOLLOW)]
            if grow:
                task = "Tool result (read_file):\n" + grow[k] + "\n\nTask: " + task
            msgs.append({"role": "user", "content": task})
            r = C.stream_chat(msgs, max_tokens=args.turn_tokens, min_tokens=args.turn_tokens, ignore_eos=True,
                              temperature=0.0, thinking=False, timeout=7200)
            u = r.get("usage") or {}
            rec["turns"].append({"turn": k + 2, "at_s": round(time.time() - t0, 1),
                                 "prompt_tokens": u.get("prompt_tokens"), "ttft_s": r.get("ttft_s"),
                                 "decode_tok_s": r.get("decode_tok_s"),
                                 "max_gap_ms": (C.chunk_stats(r) or {}).get("inter_chunk_max_ms")})
            print(f"[agent {idx}] turn {k + 2}: ttft={r.get('ttft_s'):.2f}s decode={r.get('decode_tok_s'):.1f} tok/s "
                  f"at t={time.time() - t0:.0f}s", flush=True)
            msgs.append({"role": "assistant", "content": (r.get("text") or "")})
    except Exception as exc:
        rec["error"] = repr(exc)
        print(f"[agent {idx}] ERROR {exc!r}", flush=True)
    rec["end_s"] = round(time.time() - t0, 1)
    out[idx] = rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--agents", default="64000,64000,64000,64000,64000")
    ap.add_argument("--stagger", type=float, default=3.0)
    ap.add_argument("--turns", type=int, default=4)
    ap.add_argument("--grow-tokens", type=int, default=8000, help="new tool-result tokens per follow-up turn (0 = none)")
    ap.add_argument("--turn-tokens", type=int, default=256)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    seed = args.seed if args.seed is not None else random.SystemRandom().randint(1, 2 ** 31)
    rng = random.Random(seed)
    sizes = sorted((int(x) for x in args.agents.split(",")), reverse=True)
    limit = C.max_model_len()
    built = []
    for i, n in enumerate(sizes):
        codes = N.make_codes(rng)
        room = args.turns * (args.turn_tokens + args.grow_tokens + 200) + 1024 + 600
        target = min(n, limit - room) if limit else n
        text, meta = N.build(target, seed + 7919 * i + target, C.nonce(f"agent{i}"), codes)
        grow = [C.fit_text(args.grow_tokens, seed=seed + 104729 * (i + 1) + k)["text"] for k in range(args.turns)] \
            if args.grow_tokens > 0 else []
        built.append((text, codes, meta, grow))
        print(f"built agent {i}: {meta['tokens']} tokens", flush=True)
    result = {"seed": seed, "model_limit": limit, "sizes": sizes,
              "built_tokens": [b[2]["tokens"] for b in built], "gpu_mem_before": C.gpu_memory()}
    timeline, stop = [], threading.Event()
    t0 = time.time()
    mon = threading.Thread(target=monitor, args=(stop, timeline, t0), daemon=True)
    mon.start()
    out = [None] * len(built)
    threads = []
    for i, (text, codes, _, grow) in enumerate(built):
        th = threading.Thread(target=agent, args=(i, text, codes, grow, args, t0, out))
        th.start()
        threads.append(th)
        time.sleep(args.stagger)
    for th in threads:
        th.join()
    stop.set()
    mon.join(timeout=5)
    result.update(agents=out, timeline=timeline, wall_s=round(time.time() - t0, 1), gpu_mem_after=C.gpu_memory())
    usage = [x["kv_usage"] for x in timeline if x.get("kv_usage") is not None]
    pre = [x["preemptions"] for x in timeline if x.get("preemptions") is not None]
    result["peak_kv_usage"] = max(usage) if usage else None
    result["preemptions"] = (pre[-1] - pre[0]) if len(pre) > 1 else None
    print(f"wall {result['wall_s']} s, peak KV usage {result['peak_kv_usage']}, preemptions {result['preemptions']}",
          flush=True)
    with open(args.out, "w") as fh:
        json.dump(result, fh, indent=1)
    print("wrote", args.out, flush=True)


if __name__ == "__main__":
    main()
