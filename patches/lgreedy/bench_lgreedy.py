#!/usr/bin/env python3
"""[lgreedy] Exactness and speed of the local greedy argmax on a running TP2 server (BASE, default :8030).

  exact  --out F    15 prompts: greedy without logprobs (the lgreedy path when MUSE_LOCAL_GREEDY=1) and the same
                    request with logprobs=1 (always the stock full-gather path; logprobs never change the sampled
                    tokens), token ids compared within this server, one request at a time; then 4 concurrent greedy
                    requests and 4 concurrent mixed (2 greedy + 2 sampled, so those steps fall back to the stock path),
                    plus seeded sampled requests (temp 1.0 / top_p 0.95 / top_k 64). Everything is written to F for a
                    cross-boot comparison with `compare`.
  speed  --out F    decode_ab's prose/code prompts, greedy, 1 stream, 512 tokens forced by ignore_eos ONLY (min_tokens
                    switches on logits processing, i.e. the stock path), --reps each; AL from /metrics -> step ms.
  compare A B       token-id equality of two `exact` files (e.g. MUSE_LOCAL_GREEDY=0 vs 1 boots).
"""
import argparse
import json
import os
import statistics
import sys
import threading

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "bench"))
import common as C  # noqa: E402
import decode_ab as D  # noqa: E402
import greedy_ref as G  # noqa: E402
import det_check as DC  # noqa: E402

PROMPTS = [p for _, _, p in G.PROMPTS] + list(DC.PROMPTS) + [D.PROSE, D.CODE]


def chat(prompt, temperature=0.0, logprobs=False, seed=None, max_tokens=384, extra=None):
    body = {"model": C.MODEL, "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens,
            "temperature": temperature, "return_token_ids": True,
            "chat_template_kwargs": {"reasoning_effort": "low"}}
    if temperature > 0:
        body.update({"top_p": 0.95, "top_k": 64})
    if seed is not None:
        body["seed"] = seed
    if logprobs:
        body.update({"logprobs": True, "top_logprobs": 1})
    if extra:
        body.update(extra)
    r = C.post_json("/v1/chat/completions", body, timeout=1800)
    ch = r["choices"][0]
    return {"ids": ch.get("token_ids"), "finish": ch.get("finish_reason"), "text": (ch.get("message") or {}).get(
        "content") or ""}


def first_diff(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def concurrent(jobs):
    out = [None] * len(jobs)

    def run(i, fn):
        out[i] = fn()
    th = [threading.Thread(target=run, args=(i, fn)) for i, fn in enumerate(jobs)]
    for t in th:
        t.start()
    for t in th:
        t.join()
    return out


def exact(a):
    res = {"seq_greedy": [], "seq_greedy_lp": [], "conc_greedy": [], "mixed": [], "sampled": []}
    same = 0
    for i, p in enumerate(PROMPTS):
        g = chat(p)
        gl = chat(p, logprobs=True)
        d = first_diff(g["ids"], gl["ids"])
        same += d is None
        res["seq_greedy"].append(g); res["seq_greedy_lp"].append(gl)
        print(f"[{i:2d}] greedy {len(g['ids'])} tok ({g['finish']}) vs logprobs path: "
              f"{'IDENTICAL' if d is None else f'first diff at {d}'}", flush=True)
    print(f"within-server greedy (fast) vs logprobs (stock): {same}/{len(PROMPTS)} identical", flush=True)
    res["within_server_identical"] = [same, len(PROMPTS)]
    for k in range(0, 8, 4):
        res["conc_greedy"] += concurrent([lambda p=p: chat(p) for p in PROMPTS[k:k + 4]])
    res["mixed"] = concurrent([lambda: chat(PROMPTS[8]), lambda: chat(PROMPTS[9], 1.0, seed=11),
                               lambda: chat(PROMPTS[10]), lambda: chat(PROMPTS[11], 1.0, seed=12)])
    for i, p in enumerate(PROMPTS[:6]):
        res["sampled"].append(chat(p, 1.0, seed=1000 + i))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    print("wrote", a.out)


def compare(a):
    A, B = json.load(open(a.a)), json.load(open(a.b))
    for key in ("seq_greedy", "seq_greedy_lp", "conc_greedy", "mixed", "sampled"):
        xs, ys = A.get(key, []), B.get(key, [])
        n = sum(first_diff(x["ids"], y["ids"]) is None for x, y in zip(xs, ys))
        diffs = [first_diff(x["ids"], y["ids"]) for x, y in zip(xs, ys)]
        print(f"{key:14s} {n}/{len(xs)} identical  first-diff positions {diffs}")


def speed(a):
    out = {}
    D.one("Reply with one short sentence about caching.", "greedy", argparse.Namespace(tokens=16))  # warm
    for name, prompt in (("prose", D.PROSE), ("code", D.CODE)):
        rows = []
        for _ in range(a.reps):
            before = C.metrics_snapshot()
            r = C.stream_chat([{"role": "user", "content": C.nonce("lg") + prompt}], max_tokens=512,
                              ignore_eos=True, thinking=False, timeout=3600, **C.GREEDY)
            spec = C.MetricsDelta(before, C.metrics_snapshot()).spec_decode()
            al, tps = spec.get("mean_acceptance_length"), r.get("decode_tok_s")
            rows.append({"tok_s": tps, "al": al, "step_ms": 1000 * al / tps if al and tps else None,
                         "n": (r.get("usage") or {}).get("completion_tokens")})
        out[name] = {"runs": rows, "step_ms_median": statistics.median([x["step_ms"] for x in rows]),
                     "tok_s_median": statistics.median([x["tok_s"] for x in rows]),
                     "al_median": statistics.median([x["al"] for x in rows])}
        print(f"{name}: tok/s {out[name]['tok_s_median']:.1f}  AL {out[name]['al_median']:.2f}  "
              f"step {out[name]['step_ms_median']:.2f} ms  (runs: "
              + ", ".join(f"{x['step_ms']:.2f}" for x in rows) + ")", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("exact"); e.add_argument("--out", required=True)
    s = sub.add_parser("speed"); s.add_argument("--out", required=True); s.add_argument("--reps", type=int, default=3)
    c = sub.add_parser("compare"); c.add_argument("a"); c.add_argument("b")
    a = ap.parse_args()
    {"exact": exact, "speed": speed, "compare": compare}[a.cmd](a)


if __name__ == "__main__":
    main()
