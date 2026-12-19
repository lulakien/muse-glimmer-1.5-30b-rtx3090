#!/usr/bin/env python3
"""Long-context needles in the synthetic Python-repo haystack.

Three distinct random vault codes are planted at ~10% / 50% / 90% of the
haystack (by characters of the fitted cut; token depths are close for code).
The question asks for all three; recall is k/3. The request is streamed so TTFT
and total wall time are both recorded. A fresh nonce at the start of the prompt
defeats the prefix cache.

  needle.py --lengths 16000,64000,128000 [--reps 1] [--max-tokens 64]
            [--seed N] [--out FILE]
  needle.py 64000 128000        # positional lengths also work
"""
import argparse
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NAMES = ("ALPHA", "BRAVO", "CHARLIE")
ADJ = ["cobalt", "amber", "violet", "crimson", "silver", "copper", "indigo",
       "scarlet", "azure", "olive", "rust", "jade"]
NOUN = ["heron", "falcon", "otter", "badger", "lynx", "marten", "osprey",
        "ibex", "shrike", "gecko", "puma", "raven"]
QUESTION = ("\n\nQuestion: the repository above contains exactly three deployment codes, "
            "labelled ALPHA, BRAVO and CHARLIE. What are they? "
            "Answer with the three codes only, in the form NAME: code.\n")


def make_codes(rng):
    codes = []
    while len(codes) < 3:
        code = f"{rng.choice(ADJ)}-{rng.choice(NOUN)}-{rng.randint(1000, 9999)}"
        if code not in codes:
            codes.append(code)
    return {name: code for name, code in zip(NAMES, codes)}


def needle_text(name, code):
    return f"\n# DEPLOY NOTE: vault code {name} is {code}.\n"


def compose(corpus, cut, prefix, needles, question, fractions):
    a = max(1, int(cut * fractions[0]))
    b = max(a + 1, int(cut * fractions[1]))
    c = max(b + 1, min(cut - 1, int(cut * fractions[2])))
    return (prefix + corpus[:a] + needles[0] + corpus[a:b] + needles[1]
            + corpus[b:c] + needles[2] + corpus[c:cut] + question,
            {"fractions": fractions, "cut_chars": cut, "positions_chars": [a, b, c]})


def build(target, seed, prefix, codes, tol=0.005):
    corpus = C.repo_corpus(seed=seed, min_bytes=max(400_000, target * 6))
    for _ in range(4):
        if C.count_tokens(corpus) >= target:
            break
        corpus = C.repo_corpus(seed=seed, min_bytes=max(len(corpus) * 2, target * 10))
    needles = [needle_text(n, codes[n]) for n in NAMES]
    lo, hi, best = 0, len(corpus), None
    for _ in range(28):
        mid = (lo + hi) // 2
        text, meta = compose(corpus, mid, prefix, needles, QUESTION, (0.10, 0.50, 0.90))
        n = C.count_tokens(text)
        err = abs(n - target) / float(target or 1)
        if best is None or err < best[0]:
            best = (err, text, n, meta)
        if err <= tol:
            break
        if n < target:
            lo = mid + 1
        else:
            hi = mid - 1
        if lo > hi:
            break
    err, text, n, meta = best
    meta.update(tokens=n, target=target, error_frac=err)
    return text, meta


def parse_lengths(args):
    vals = []
    if args.lengths_pos:
        vals = args.lengths_pos
    else:
        vals = [int(x) for x in args.lengths.split(",") if x.strip()]
    return vals


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("lengths_pos", nargs="*", type=int,
                    help="target token lengths (overrides --lengths)")
    ap.add_argument("--lengths", default="16000,64000,128000")
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=None,
                    help="default: random, so codes/needles are not memorised")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "needle.json"))
    args = ap.parse_args()

    seed = args.seed if args.seed is not None else random.SystemRandom().randint(1, 2 ** 31)
    rng = random.Random(seed)
    limit = C.max_model_len()
    out = {"seed": seed, "model_limit": limit, "lengths": {}}
    for target in parse_lengths(args):
        effective = target
        if limit:
            effective = min(effective, limit - args.max_tokens - 64)
        codes = make_codes(rng)
        first_nonce = C.nonce("needle")
        text, meta = build(effective, seed + target, first_nonce, codes)
        print(f"target={target} built={meta['tokens']} err={meta['error_frac'] * 100:.2f}% "
              f"limit={limit}", flush=True)
        runs = []
        for rep in range(args.reps):
            prompt = text
            if rep:
                prompt = text.replace(first_nonce, C.nonce("needle"), 1)
            before = C.metrics_snapshot()
            res = C.stream_chat(
                [{"role": "user", "content": prompt}],
                max_tokens=args.max_tokens, ignore_eos=False,
                temperature=0.0, thinking=False, timeout=3600)
            after = C.metrics_snapshot()
            delta = C.MetricsDelta(before, after)
            answer = (res.get("text") or res.get("reasoning") or "").strip()
            scored = answer.lower()
            found = [name for name in NAMES if codes[name].lower() in scored]
            run = {
                "prompt_tokens": (res.get("usage") or {}).get("prompt_tokens"),
                "ttft_s": res.get("ttft_s"),
                "wall_s": res.get("wall_s"),
                "decode_tok_s": res.get("decode_tok_s"),
                "finish_reason": res.get("finish_reason"),
                "completion_tokens": (res.get("usage") or {}).get("completion_tokens"),
                "recall": len(found),
                "recall_str": f"{len(found)}/3",
                "found": found,
                "prefix_hits": int(round(delta.prefix_cache()["hits"])),
                "answer": answer[:400],
                "codes": codes,
            }
            runs.append(run)
            print(f"  rep {rep + 1}: recall={run['recall_str']} "
                  f"prompt={run['prompt_tokens']} ttft={run['ttft_s']} "
                  f"total={run['wall_s']} hits={run['prefix_hits']}", flush=True)
        out["lengths"][str(target)] = {"effective_target": effective, **meta,
                                       "codes": codes, "runs": runs,
                                       "recall_best": max(r["recall"] for r in runs),
                                       "recall_mean": sum(r["recall"] for r in runs) / len(runs)}
    C.write_result(args.out, out, args)
    print("wrote", args.out, flush=True)


if __name__ == "__main__":
    main()
