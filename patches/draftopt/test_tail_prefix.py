#!/usr/bin/env python3
"""[draftopt tail] Prefix-cache behaviour around skipped drafter context (MUSE_DRAFT_TAIL=1) on a running server.

  A  cold: X (~XK tokens of code) + Y (~YK tokens) + question            -> A's drafter K/V below its own tail
                                                                           is never backed with TAIL=1
  B  diverges inside A's skipped region: X + short question            -> hit + drafter context for B's window
  C  agent-turn extension of A: A + A's answer + new user turn         -> full hit expected either way
  A2 exact repeat of A                                                 -> full hit expected either way

Per request: cached prompt tokens (prompt_tokens_details), TTFT, decode tok/s, acceptance length (/metrics
delta) and a hash of the greedy text (must not depend on TAIL: the target verifies every token).
usage: test_tail_prefix.py [--x 20000] [--y 6000] [--max-tokens 192] [--out FILE]   (BASE env as bench/common.py)
"""
import argparse
import hashlib
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "bench"))
import common as C  # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")


def toks(text):
    return C.tokenize(text)


def detok(ids):
    return C.post_json("/detokenize", {"model": C.MODEL, "tokens": ids})["prompt"]


def run(label, messages, max_tokens):
    before = C.metrics_snapshot()
    r = C.stream_chat(messages, max_tokens=max_tokens, min_tokens=max_tokens, ignore_eos=True, thinking=False,
                      temperature=0, timeout=3600)
    spec = C.MetricsDelta(before, C.metrics_snapshot()).spec_decode()
    usage = r.get("usage") or {}
    cached = ((usage.get("prompt_tokens_details") or {}).get("cached_tokens"))
    text = r.get("text") or ""
    row = {"label": label, "prompt_tokens": usage.get("prompt_tokens"), "cached_tokens": cached,
           "ttft_s": r.get("ttft_s"), "decode_tok_s": r.get("decode_tok_s"),
           "accept_len": spec.get("mean_acceptance_length"),
           "text_sha": hashlib.sha256(text.encode()).hexdigest()[:16], "text": text}
    print(f"{label:3s} prompt {row['prompt_tokens']} cached {cached} ttft {row['ttft_s']:.2f}s "
          f"decode {row['decode_tok_s']:.0f} tok/s AL {row['accept_len'] or 0:.2f} sha {row['text_sha']}", flush=True)
    return row, text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--x", type=int, default=20000)
    ap.add_argument("--y", type=int, default=6000)
    ap.add_argument("--max-tokens", type=int, default=192)
    ap.add_argument("--out")
    a = ap.parse_args()
    src = "".join(open(os.path.join(ROOT, p)).read() for p in
                  ("bench/common.py", "bench/agent_stream.py", "bench/decode_ab.py", "bench/needle.py",
                   "scripts/trace_summary.py", "bench/toolcall_parity.py"))
    ids = toks(src * (1 + (a.x + a.y) // max(1, len(toks(src)))))
    nonce = C.nonce("tail")
    x = nonce + detok(ids[: a.x])
    y = detok(ids[a.x : a.x + a.y])
    rows = []
    msg_a = [{"role": "user", "content": x + y + "\n\nWhat does the last function above do? Answer briefly."}]
    r, text_a = run("A", msg_a, a.max_tokens)
    rows.append(r)
    msg_b = [{"role": "user", "content": x + "\n\nList three helper functions defined above."}]
    r, _ = run("B", msg_b, a.max_tokens)
    rows.append(r)
    msg_c = msg_a + [{"role": "assistant", "content": text_a},
                     {"role": "user", "content": "Now write a unit test for it."}]
    r, _ = run("C", msg_c, a.max_tokens)
    rows.append(r)
    r, _ = run("A2", msg_a, a.max_tokens)
    rows.append(r)
    if a.out:
        with open(a.out, "w") as fh:
            json.dump(rows, fh, indent=1)


if __name__ == "__main__":
    main()
