#!/usr/bin/env python3
"""Build the trimmed draft-vocabulary order for Muse Glimmer's DFlash-2 drafter (`draftopt` [draft-vocab],
port of ~/ai/qwen4-35b-3090/tools/draft_vocab.py): token ids by frequency in PUBLIC assistant-style text
(UltraChat answers, CodeFeedback answers, Turkish Wikipedia), most frequent first, plus a coverage report on
held-out text. Never fed with the user's own session logs. Runs on CPU inside the pinned image:

  nice docker run --rm -v ~/data/models/muse-glimmer-1.5-30b-w4a16-lmh4-emb4:/m:ro -v ~/ai/data/vocabfreq:/d:ro \\
    -v $PWD:/w --entrypoint python3 $IMAGE /w/tools/draft_vocab.py --model /m --data /d \\
    --out /w/quant/draft_vocab_order.npy

The order covers every token seen; unseen tokens follow in id order. Added/special tokens are written to
<out>_special.txt; quant/make_draft_vocab.py always keeps them."""
import argparse
import glob
import os
import random

import json

import numpy as np


def texts(data, which, limit):
    """Pre-extracted <data>/<which>.jsonl ({"text": ...} per line, see --extract) if present, else the raw sets."""
    if os.path.exists(f"{data}/{which}.jsonl"):
        with open(f"{data}/{which}.jsonl") as fh:
            return [json.loads(line)["text"] for line in fh][:limit]
    import pyarrow.parquet as pq
    out = []
    if which == "prose":
        for f in sorted(glob.glob(f"{data}/ultrachat/**/*.parquet", recursive=True)):
            for msgs in pq.read_table(f, columns=["messages"]).column("messages").to_pylist():
                out += [m["content"] for m in msgs if m["role"] == "assistant"]
                if len(out) >= limit:
                    return out
    elif which == "code":
        for f in sorted(glob.glob(f"{data}/codefeedback/**/*.jsonl", recursive=True)
                        + glob.glob(f"{data}/codefeedback/**/*.parquet", recursive=True)):
            if f.endswith(".parquet"):
                rows = pq.read_table(f).to_pylist()
            else:
                rows = [json.loads(line) for line in open(f)]
            for r in rows:
                a = r.get("answer") or r.get("output") or ""
                if a:
                    out.append(a)
                if len(out) >= limit:
                    return out
    elif which == "tr":
        for f in sorted(glob.glob(f"{data}/wiki_tr/**/*.parquet", recursive=True)):
            for t in pq.read_table(f, columns=["text"]).column("text").to_pylist():
                out.append(t[:4000])
                if len(out) >= limit:
                    return out
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model")
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=60000, help="documents per domain")
    ap.add_argument("--weights", default="prose=0.45,code=0.40,tr=0.15")
    ap.add_argument("--extract", help="only write <dir>/<domain>.jsonl from the raw sets (host python with pyarrow; "
                    "the image has transformers but no pyarrow)")
    a = ap.parse_args()
    if a.extract:
        os.makedirs(a.extract, exist_ok=True)
        for dom in ("prose", "code", "tr"):
            docs = texts(a.data, dom, a.limit)
            with open(f"{a.extract}/{dom}.jsonl", "w") as fh:
                for t in docs:
                    fh.write(json.dumps({"text": t}) + "\n")
            print(dom, len(docs))
        return
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
    vocab = len(tok)
    weights = {k: float(v) for k, v in (x.split("=") for x in a.weights.split(","))}
    freq = np.zeros(vocab + 1024, dtype=np.float64)
    held = {}
    for dom, w in weights.items():
        docs = texts(a.data, dom, a.limit)
        if not docs:
            print(f"{dom}: no data, skipped")
            continue
        random.Random(0).shuffle(docs)
        cut = max(1, len(docs) // 20)
        held[dom], train = docs[:cut], docs[cut:]
        c = np.zeros_like(freq)
        n = 0
        for i in range(0, len(train), 512):
            for ids in tok(train[i:i + 512], add_special_tokens=False)["input_ids"]:
                np.add.at(c, ids, 1)
                n += len(ids)
        print(f"{dom}: {len(train)} docs, {n} tokens, {int((c > 0).sum())} distinct")
        freq += w * c / max(n, 1)
    seen = np.flatnonzero(freq > 0)
    order = seen[np.argsort(-freq[seen], kind="stable")]
    rest = np.setdiff1d(np.arange(vocab), order)
    order = np.concatenate([order, rest]).astype(np.int32)
    np.save(a.out, order)
    special = sorted(tok.added_tokens_decoder.keys())
    print(f"vocab {vocab}; added/special tokens: {len(special)} (ids {special[:3]}..{special[-3:]})")
    with open(os.path.splitext(a.out)[0] + "_special.txt", "w") as f:
        f.write(",".join(str(t) for t in special) + "\n")
    print("\nheld-out coverage (fraction of tokens inside the top-K set):")
    ks = [16384, 32768, 49152, 65536, 81920, 98304, 131072]
    print("| domain | " + " | ".join(f"K={k // 1024}K" for k in ks) + " |")
    print("|---" * (len(ks) + 1) + "|")
    rank = np.full(vocab + 1024, 1 << 30, dtype=np.int64)
    rank[order] = np.arange(len(order))
    for dom, docs in held.items():
        ids = np.concatenate([np.asarray(x, dtype=np.int64)
                              for x in tok(docs, add_special_tokens=False)["input_ids"] if x])
        r = rank[ids]
        print(f"| {dom} ({len(ids)} tok) | " + " | ".join(f"{(r < k).mean() * 100:.2f}%" for k in ks) + " |")


if __name__ == "__main__":
    main()
