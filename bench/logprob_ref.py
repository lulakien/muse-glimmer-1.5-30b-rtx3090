#!/usr/bin/env python3
"""Teacher-forced per-token log-probs on fixed texts, for numerics A/B against an A/A noise floor.

  logprob_ref.py record --out REF.json        # this server's per-token logprob + top-1 token per position
  logprob_ref.py compare --ref REF.json [--out CMP.json]
     -> mean |dlogprob|, p99 |dlogprob|, top-1 agreement, mean NLL of both (same token positions)

Texts: bench/texts.py TEXTS + PASSAGES + EXTRA (prose, code, math, JSON, multilingual) and ~3K tokens of the
seeded synthetic code repo. Uses vLLM's prompt_logprobs (POST /v1/completions, max_tokens 1).
--long CHARS: instead, ONE prompt of all texts followed by the repo corpus, cut to CHARS characters (e.g. 80000,
~24K tokens: several full prefill chunks), to exercise the chunked/split prefill path.
"""
import argparse
import json
import os
import statistics as st
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402
import texts as T  # noqa: E402


def corpus(long_chars=0):
    out = {f"text:{name}": text for name, text in T.TEXTS.items()}
    out["repo_code"] = C.repo_corpus(seed=7)[:12000]
    if long_chars:
        text = "\n\n".join(out.values()) + "\n\n" + C.repo_corpus(seed=7)[12000:]
        return {f"long{long_chars}": text[:long_chars]}
    return out


def score(text):
    ids = C.tokenize(text)
    r = C.post_json("/v1/completions", {"model": C.MODEL, "prompt": text, "max_tokens": 1,
                                        "temperature": 0, "prompt_logprobs": 1})
    plp = r["choices"][0]["prompt_logprobs"]
    lps, tops = [], []
    for pos, d in enumerate(plp):
        if not d:
            continue  # first position has no logprob
        actual = d.get(str(ids[pos])) if pos < len(ids) else None
        if actual is None:
            continue
        lps.append(actual["logprob"])
        tops.append(min(d.items(), key=lambda kv: kv[1].get("rank", 1 << 30))[0])
    return {"logprobs": lps, "top1": tops}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["record", "compare"])
    ap.add_argument("--ref")
    ap.add_argument("--out", default="logprob_ref.json")
    ap.add_argument("--long", type=int, default=0, metavar="CHARS")
    a = ap.parse_args()
    data = {name: score(text) for name, text in corpus(a.long).items()}
    if a.mode == "record":
        C.write_result(a.out, {"texts": data}, a)
        n = sum(len(v["logprobs"]) for v in data.values())
        print(f"recorded {len(data)} texts, {n} tokens -> {a.out}")
        return
    ref = json.load(open(a.ref))["texts"]
    d, agree, n, nll_a, nll_b = [], 0, 0, [], []
    for name, v in data.items():
        r = ref.get(name)
        if not r:
            continue
        k = min(len(v["logprobs"]), len(r["logprobs"]))
        for i in range(k):
            d.append(abs(v["logprobs"][i] - r["logprobs"][i]))
            agree += v["top1"][i] == r["top1"][i]
            nll_a.append(-r["logprobs"][i]); nll_b.append(-v["logprobs"][i])
        n += k
    d.sort()
    res = {"tokens": n, "mean_abs_dlogprob": st.mean(d), "p99_abs_dlogprob": d[int(0.99 * (len(d) - 1))],
           "top1_agreement": agree / n, "nll_ref": st.mean(nll_a), "nll_new": st.mean(nll_b)}
    C.write_result(a.out, res, a)
    print(json.dumps(res))


if __name__ == "__main__":
    main()
