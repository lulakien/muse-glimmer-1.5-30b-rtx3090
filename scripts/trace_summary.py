#!/usr/bin/env python3
"""Summarize a torch-profiler Chrome trace from a vLLM worker: GPU kernel time by kernel/category,
GPU busy vs. wall span (idle = launch/CPU/sync gaps), memcpy/NCCL share.

usage: trace_summary.py TRACE.json[.gz] [--top 40] [--window-ms START END]
"""
import argparse
import collections
import gzip
import json
import re

CATS = [  # first match wins; patterns on the lowercased kernel name
    ("nccl/allreduce", r"nccl|allreduce|all_reduce|cross_device"),
    ("hostar", r"hostar|hostag"),
    ("humming", r"humming"),
    ("moe_marlin", r"marlin|moe_wna16|wna16"),
    ("moe_other", r"moe|topk_softmax|align_block|expert"),
    ("qsa_attn", r"qsa|sparse_attn|sparse_attention|flash_fwd|attn"),
    ("indexer_topk", r"indexer|persistent_topk|topk"),
    ("gdn", r"gated_delta|delta_rule|recurrent|chunk_|fla_|causal_conv|conv1d|l2norm"),
    ("hc", r"hc_|hyper"),
    ("ple_ngram", r"ple|ngram|engram"),
    ("gemm", r"gemm|sm80_xmma|cutlass|ampere_|cublas|s16816|matmul|splitk"),
    ("norm/act", r"rms|norm|silu|gelu|act_and_mul|softplus|sigmoid"),
    ("sampling", r"sampl|argmax|softmax|logit|top_p|top_k|rejection"),
    ("copy/elementwise", r"elementwise|copy|fill|cat|index|gather|scatter|reduce_kernel|vectorized"),
]


def cat_of(name):
    n = name.lower()
    for c, pat in CATS:
        if re.search(pat, n):
            return c
    return "other"


def short(name, n=110):
    name = re.sub(r"<.*>", "<>", name)
    return name if len(name) <= n else name[: n - 3] + "..."


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trace")
    ap.add_argument("--top", type=int, default=40)
    ap.add_argument("--window-ms", nargs=2, type=float, help="relative to first GPU event")
    a = ap.parse_args()
    op = gzip.open if a.trace.endswith(".gz") else open
    with op(a.trace, "rt") as f:
        tr = json.load(f)
    ev = tr["traceEvents"] if isinstance(tr, dict) else tr
    gpu = [e for e in ev if e.get("ph") == "X" and e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")]
    if not gpu:
        print("no GPU events")
        return
    t0 = min(e["ts"] for e in gpu)
    if a.window_ms:
        lo, hi = t0 + a.window_ms[0] * 1e3, t0 + a.window_ms[1] * 1e3
        gpu = [e for e in gpu if lo <= e["ts"] <= hi]
    by_stream = collections.defaultdict(list)
    for e in gpu:
        by_stream[(e.get("pid"), e.get("tid"))].append(e)
    span_lo = min(e["ts"] for e in gpu)
    span_hi = max(e["ts"] + e["dur"] for e in gpu)
    span = span_hi - span_lo
    # union of busy intervals across all streams of the device(s)
    iv = sorted((e["ts"], e["ts"] + e["dur"]) for e in gpu)
    busy, cur_s, cur_e = 0.0, iv[0][0], iv[0][1]
    for s, en in iv[1:]:
        if s > cur_e:
            busy += cur_e - cur_s
            cur_s, cur_e = s, en
        else:
            cur_e = max(cur_e, en)
    busy += cur_e - cur_s
    tot = sum(e["dur"] for e in gpu)
    print(f"GPU events {len(gpu)}  streams {len(by_stream)}  span {span/1e3:.2f} ms  busy(union) {busy/1e3:.2f} ms "
          f"({100*busy/span:.1f}%)  sum(kernel) {tot/1e3:.2f} ms")
    cats = collections.Counter()
    cnt = collections.Counter()
    names = collections.Counter()
    ncnt = collections.Counter()
    for e in gpu:
        c = cat_of(e["name"]) if e["cat"] == "kernel" else e["cat"]
        cats[c] += e["dur"]
        cnt[c] += 1
        names[short(e["name"])] += e["dur"]
        ncnt[short(e["name"])] += 1
    print("\n| category | ms | % of kernel sum | launches |\n|---|---|---|---|")
    for c, d in cats.most_common():
        print(f"| {c} | {d/1e3:.2f} | {100*d/tot:.1f} | {cnt[c]} |")
    print(f"\n| top kernels | ms | % | n | avg us |\n|---|---|---|---|---|")
    for n, d in names.most_common(a.top):
        print(f"| `{n}` | {d/1e3:.2f} | {100*d/tot:.1f} | {ncnt[n]} | {d/ncnt[n]:.1f} |")


if __name__ == "__main__":
    main()
