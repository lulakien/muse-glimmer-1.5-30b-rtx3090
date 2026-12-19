#!/usr/bin/env python3
"""One-shot very-long-context probe (one cold prefill): needle retrieval + warm follow-up decode.

Turn 1: needle.py's haystack (synthetic Python repo, 3 vault codes at 10/50/90%) of ~N tokens; streamed, greedy,
        thinking off -> cold TTFT, prefill tok/s, recall k/3.
Turn 2: same conversation + turn-1 answer + a coding follow-up, forced M tokens (min_tokens = max_tokens) -> warm
        TTFT (prefix-cache hit on the whole haystack), decode tok/s, spec-decode acceptance at that context.

  long_probe.py --tokens 1000000 [--follow-tokens 512] [--seed N] --out FILE
"""
import argparse
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402
import needle as N  # noqa: E402

FOLLOW = ("Thanks. Now write a small Python module `vault_codes.py` with a function `parse_codes(text)` that extracts "
          "every 'vault code NAME is CODE' note from a repository dump like the one above and returns a dict, plus "
          "three pytest tests that use the three codes you found. Output only the code.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, default=1000000)
    ap.add_argument("--answer-tokens", type=int, default=1024)
    ap.add_argument("--follow-tokens", type=int, default=512)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    seed = args.seed if args.seed is not None else random.SystemRandom().randint(1, 2 ** 31)
    rng = random.Random(seed)
    limit = C.max_model_len()
    target = min(args.tokens, (limit or args.tokens) - args.answer_tokens - args.follow_tokens - 600)
    codes = N.make_codes(rng)
    text, meta = N.build(target, seed + target, C.nonce("long"), codes)
    print(f"built {meta['tokens']} tokens (target {target}, limit {limit})", flush=True)
    out = {"seed": seed, "model_limit": limit, "build": meta, "codes": codes, "gpu_mem_before": C.gpu_memory()}

    msgs = [{"role": "user", "content": text}]
    before = C.metrics_snapshot()
    r1 = C.stream_chat(msgs, max_tokens=args.answer_tokens, ignore_eos=False, temperature=0.0, thinking=False,
                       timeout=7200)
    d1 = C.MetricsDelta(before, C.metrics_snapshot())
    answer = (r1.get("text") or r1.get("reasoning") or "").strip()
    found = [n for n in N.NAMES if codes[n].lower() in answer.lower()]
    p_tok = (r1.get("usage") or {}).get("prompt_tokens")
    out["turn1"] = {"prompt_tokens": p_tok, "ttft_s": r1.get("ttft_s"), "wall_s": r1.get("wall_s"),
                    "prefill_tok_s": (p_tok / r1["ttft_s"]) if p_tok and r1.get("ttft_s") else None,
                    "recall": f"{len(found)}/3", "found": found, "answer": answer[:600],
                    "spec": d1.spec_decode(), "prefix_hits": d1.prefix_cache()}
    print(f"turn1: prompt={p_tok} cold ttft={r1.get('ttft_s'):.1f}s recall={len(found)}/3 answer={answer[:160]!r}",
          flush=True)

    msgs += [{"role": "assistant", "content": answer}, {"role": "user", "content": FOLLOW}]
    before = C.metrics_snapshot()
    r2 = C.stream_chat(msgs, max_tokens=args.follow_tokens, min_tokens=args.follow_tokens, ignore_eos=True,
                       temperature=0.0, thinking=False, timeout=7200)
    d2 = C.MetricsDelta(before, C.metrics_snapshot())
    sp = d2.spec_decode()
    out["turn2"] = {"prompt_tokens": (r2.get("usage") or {}).get("prompt_tokens"), "ttft_s": r2.get("ttft_s"),
                    "decode_tok_s": r2.get("decode_tok_s"), "completion_tokens": (r2.get("usage") or {}).get(
                        "completion_tokens"), "spec": sp, "prefix_hits": d2.prefix_cache(),
                    "text_head": (r2.get("text") or "")[:400]}
    print(f"turn2: warm ttft={r2.get('ttft_s'):.2f}s decode={r2.get('decode_tok_s'):.1f} tok/s spec={sp} "
          f"hits={d2.prefix_cache()}", flush=True)
    out["gpu_mem_after"] = C.gpu_memory()
    with open(args.out, "w") as fh:
        json.dump(out, fh, indent=1)
    print("wrote", args.out, flush=True)


if __name__ == "__main__":
    main()
