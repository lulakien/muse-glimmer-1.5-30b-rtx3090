#!/usr/bin/env python3
"""Split two kl_ref.py compare results (base, candidate) by whether a row's document went through the W4A8 path.

With one document in flight and --max-num-batched-tokens 2048 the prompt is prefilled in 2048-token chunks; pov
(and with it W4A8) runs a chunk only if it has >= MIN_TOKENS (MUSE_POV_MIN_TOKENS, 1024) tokens. A row is "direct"
if the chunk holding its position ran W4A8, "kv" if only earlier chunks did (it reads W4A8-built KV), "none" if the
whole document stayed on the W4A16 path. Paired deltas use the same rows of both files.
usage: tests/w4a8_kl_cov.py BASE.npz CAND.npz [--chunk 2048] [--min-tokens 1024]
"""
import argparse
import json

import numpy as np


def load(p):
    z = np.load(p)
    return {k: z[k] for k in z.files}, json.loads(str(z["meta"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base")
    ap.add_argument("cand")
    ap.add_argument("--chunk", type=int, default=2048)
    ap.add_argument("--min-tokens", type=int, default=1024)
    a = ap.parse_args()
    b, mb = load(a.base)
    c, mc = load(a.cand)
    assert np.array_equal(b["doc"], c["doc"]), "different row sets"
    doc = b["doc"]
    n_docs = int(doc.max()) + 1
    cls = np.empty(len(doc), dtype="<U6")
    for d in range(n_docs):
        idx = np.nonzero(doc == d)[0]
        L = len(idx) + 1  # tokens in the document (rows predict tokens 1..L-1)
        pos = np.arange(len(idx))
        ch = pos // a.chunk
        n_ch = -(-L // a.chunk)
        ch_len = np.array([min(a.chunk, L - i * a.chunk) for i in range(n_ch)])
        w = ch_len >= a.min_tokens
        first = np.argmax(w) if w.any() else n_ch
        direct = w[ch]
        kv = (~direct) & (ch > first)
        cls[idx] = np.where(direct, "direct", np.where(kv, "kv", "none"))
    print(f"{a.base} vs {a.cand}")
    print(f"{'rows':>8s} {'class':>7s} {'KL base':>10s} {'KL cand':>10s} {'dKL':>10s} {'rel':>7s} "
          f"{'top1 b':>7s} {'top1 c':>7s} {'|dlp| b':>8s} {'|dlp| c':>8s}")
    for k in ("direct", "kv", "none", "all"):
        m = np.ones(len(doc), bool) if k == "all" else cls == k
        if not m.any():
            continue
        kb, kc = b["kl"][m].mean(), c["kl"][m].mean()
        print(f"{m.sum():8d} {k:>7s} {kb:10.5f} {kc:10.5f} {kc - kb:+10.5f} {(kc - kb) / kb:+7.1%} "
              f"{b['top1'][m].mean():7.4f} {c['top1'][m].mean():7.4f} {b['dlp'][m].mean():8.4f} "
              f"{c['dlp'][m].mean():8.4f}")
    # per slice, direct rows only
    slices = np.array([d["slice"] for d in mb["docs"]])[doc]
    for s in sorted(set(slices)):
        m = (slices == s) & (cls == "direct")
        if m.any():
            kb, kc = b["kl"][m].mean(), c["kl"][m].mean()
            print(f"{m.sum():8d} {'d/' + s:>7s} {kb:10.5f} {kc:10.5f} {kc - kb:+10.5f} {(kc - kb) / kb:+7.1%}")
    # document-level paired bootstrap of dKL on direct rows
    m = cls == "direct"
    if m.any():
        ds_b = np.bincount(doc[m], weights=b["kl"][m], minlength=n_docs)
        ds_c = np.bincount(doc[m], weights=c["kl"][m], minlength=n_docs)
        cnt = np.bincount(doc[m], minlength=n_docs).astype(float)
        rng = np.random.default_rng(0)
        bs = rng.integers(0, n_docs, size=(2000, n_docs))
        d = (ds_c[bs].sum(1) - ds_b[bs].sum(1)) / np.maximum(cnt[bs].sum(1), 1)
        lo, hi = np.percentile(d, [2.5, 97.5])
        print(f"direct rows: dKL 95% CI (doc bootstrap) [{lo:+.5f}, {hi:+.5f}]")


if __name__ == "__main__":
    main()
