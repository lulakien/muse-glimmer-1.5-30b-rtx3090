#!/usr/bin/env python3
"""Teacher-forced NLL / perplexity on the six fixed texts.

Uses vLLM's prompt_logprobs extension: POST /v1/completions with
"prompt_logprobs": 0 and max_tokens 1, then averages the negative log-prob of
every prompt token. Texts are the reference recipe's bench/texts.py (885
tokens), so the overall mean NLL is comparable to its published 0.979.

  nll.py [--out results/nll.json]
"""
import argparse
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402
from texts import TEXTS  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REFERENCE_PUBLISHED_NLL = 0.979  # recipe README, 885 tokens, MTP=1 bf16 KV


def text_nll(text):
    r = C.completions_once(text, max_tokens=1, temperature=0.0,
                           extra={"prompt_logprobs": 0}, timeout=900)
    rows = (r.get("choices") or [{}])[0].get("prompt_logprobs") or []
    lps = []
    for pos in rows:
        if not pos:
            continue
        val = next(iter(pos.values()))
        lp = val.get("logprob") if isinstance(val, dict) else None
        if isinstance(lp, (int, float)):
            lps.append(float(lp))
    if not lps:
        raise RuntimeError("prompt_logprobs missing or empty; is this a vLLM server?")
    nll = -sum(lps) / len(lps)
    return {"tokens": len(lps), "nll": nll, "ppl": math.exp(min(nll, 50.0))}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "nll.json"))
    args = ap.parse_args()

    per_text = {}
    total_tokens = 0
    total_nll = 0.0
    for name, text in TEXTS.items():
        row = text_nll(text)
        per_text[name] = row
        total_tokens += row["tokens"]
        total_nll += row["nll"] * row["tokens"]
        print(f"{name}: tokens={row['tokens']} nll={row['nll']:.4f} ppl={row['ppl']:.3f}",
              flush=True)
    mean_nll = total_nll / total_tokens if total_tokens else None
    out = {"texts": per_text,
           "tokens": total_tokens,
           "mean_nll": mean_nll,
           "ppl": math.exp(min(mean_nll, 50.0)) if mean_nll is not None else None,
           "reference_published_mean_nll": REFERENCE_PUBLISHED_NLL}
    C.write_result(args.out, out, args)
    print(f"overall: tokens={total_tokens} mean_nll={mean_nll:.4f} "
          f"ppl={out['ppl']:.3f} (recipe published {REFERENCE_PUBLISHED_NLL})", flush=True)
    print("wrote", args.out, flush=True)


if __name__ == "__main__":
    main()
