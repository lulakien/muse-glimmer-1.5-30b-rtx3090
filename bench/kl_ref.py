#!/usr/bin/env python3
"""Teacher-forced quality vs Meta's BF16 model: KL(BF16 || served) on a fixed ~250K-token corpus.

  kl_ref.py compare --label NAME            # score the running server against the cached BF16 reference
  kl_ref.py report results/quality/A.npz results/quality/B.npz ... [--base A]   # table + paired bootstrap CIs
  kl_ref.py record --k 64 --out REF.npz     # (one-time) dump a server's top-K prompt logprobs as a reference

Corpus: data/quality/corpus.jsonl (token ids; code / tool / prose slices; provenance in data/quality/MANIFEST.md).
Reference: data/quality/ref_bf16.npz (Meta's BF16 checkpoint, bf16 activations, fp32 lm_head output, top-64).
How to run and the acceptance rule: notes/quality.md.

The server must be started with --enable-scale-out (e.g. VLLM_EXTRA=--enable-scale-out launch/general.sh): compare
uses /inference/v1/generate with sampling_params.prompt_logprob_token_ids, which scores the reference's top-K token
ids at every prompt row on the served model, so the KL is computed on the SAME support for every config.

Estimator (per prompt row t, P = BF16 reference, Q = served):
  S_t = reference top-K ids (K=20 default) plus the actual next token y_t;
  KL_t = sum_{i in S_t} p_i (log p_i - log q_i) + p_tail log(p_tail / q_tail),
  p_tail = 1 - sum_{S_t} p_i, q_tail = 1 - sum_{S_t} q_i (each clipped at 1e-12).
This is the exact KL between P and Q coarsened to {each token of S_t} + {one bucket for the rest of the vocab}: >= 0,
a lower bound on the full-vocabulary KL (data-processing inequality), and the partition depends only on the
reference, so configs are ranked on identical terms. `ref_mass` in the output is the mean reference mass inside S_t.
Other metrics: |dlogprob| of the actual next token, top-1 agreement (served argmax == reference argmax), NLL of the
actual next token under each model. CIs: cluster bootstrap over documents (2000 resamples, fixed seed); deltas vs a
base config are paired (same resampled documents).

--fallback: plain /v1/completions prompt_logprobs (top-20) for servers without --enable-scale-out. Reference ids
missing from the served top-20 then go to the tail bucket on both sides (a coarser partition: smaller KL, NOT
comparable with exact-mode numbers; compare configs in one mode only).
"""
import argparse
import base64
import concurrent.futures as cf
import hashlib
import io
import json
import os
import sys
import time
import urllib.error
import urllib.request

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE = os.environ.get("BASE", "http://127.0.0.1:8030").rstrip("/")
MODEL = os.environ.get("MODEL", "muse-glimmer-1.5-30b")
CORPUS = os.path.join(ROOT, "data", "quality", "corpus.jsonl")
REF = os.path.join(ROOT, "data", "quality", "ref_bf16.npz")
SLICES = ("code", "tool", "prose")
ROLE_NAMES = ["text", "system", "user", "tool_output", "reasoning", "reply", "tool_call", "structure"]
GEN_ROLES = (4, 5, 6)  # tokens the model itself generates in a conversation: reasoning, replies, tool calls
CTX_ROLES = (0, 2, 3)  # raw text documents, user messages, tool outputs
SYS_ROLES = (1, 7)  # system prompt (template preamble, tool schemas) and chat structure tokens
GROUPS = ("all",) + SLICES + ("gen", "ctx", "sys")
METRICS = ("kl", "dlp", "top1", "nll_ref", "nll_srv")
EPS = 1e-12


# ------------------------------------------------------------------------------------------------- corpus / http
def load_corpus(path=CORPUS):
    docs = [json.loads(l) for l in open(path)]
    h = hashlib.sha256(json.dumps([d["ids"] for d in docs]).encode()).hexdigest()[:16]
    return docs, h


def post(path, body, timeout=3600):
    req = urllib.request.Request(BASE + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", "replace")[:1500]
        if e.code in (403, 404) and path.startswith("/inference"):
            sys.exit(f"{path} -> HTTP {e.code}: start the server with --enable-scale-out "
                     f"(VLLM_EXTRA=--enable-scale-out), or use --fallback.\n{detail}")
        raise RuntimeError(f"POST {path} -> HTTP {e.code}: {detail}") from None


def generate(ids, sp):
    return post("/inference/v1/generate", {"model": MODEL, "token_ids": ids, "output_mode": "tokens",
                                           "sampling_params": {"max_tokens": 1, "temperature": 0.0,
                                                               "detokenize": False, **sp}})


def rows_of(plp, ids):
    """prompt_logprobs list (entry j predicts ids[j]; entry 0 is None) -> per-row dicts {token_id: (lp, rank)}."""
    out = []
    for j in range(1, len(ids)):
        d = plp[j] or {}
        out.append({int(k): (v["logprob"], v.get("rank")) for k, v in d.items()})
    return out


def server_info():
    info = {"base": BASE}
    try:
        with urllib.request.urlopen(BASE + "/v1/models", timeout=10) as r:
            m = json.loads(r.read())["data"][0]
            info.update(model=m.get("id"), root=m.get("root"), max_model_len=m.get("max_model_len"))
    except Exception as e:  # noqa: BLE001
        info["error"] = str(e)
    return info


# ------------------------------------------------------------------------------------------------- record
def cmd_record(a):
    docs, chash = load_corpus(a.corpus)
    docs = docs[:a.limit_docs] if a.limit_docs else docs
    K = a.k
    ids_l, lp_l, tgt_l, rank_l, off = [], [], [], [], [0]
    t0 = time.time()
    for n, d in enumerate(docs):
        ids = d["ids"]
        r = generate(ids, {"prompt_logprobs": K})
        rows = rows_of(r["prompt_logprobs"], ids)
        R = len(rows)
        tid = np.full((R, K), -1, np.int32)
        tlp = np.full((R, K), -np.inf, np.float32)
        tgt = np.empty(R, np.float32)
        trk = np.empty(R, np.int32)
        for i, row in enumerate(rows):
            y = ids[i + 1]
            tgt[i], trk[i] = row[y][0], row[y][1] or 0
            top = sorted(((rk, t, lp) for t, (lp, rk) in row.items() if rk is not None and rk <= K))
            for c, (_, t, lp) in enumerate(top[:K]):
                tid[i, c], tlp[i, c] = t, lp
        ids_l.append(tid); lp_l.append(tlp); tgt_l.append(tgt); rank_l.append(trk); off.append(off[-1] + R)
        if not a.quiet:
            print(f"[{n + 1}/{len(docs)}] {d['id'][:48]:48s} {R:6d} rows  {time.time() - t0:7.1f}s", flush=True)
    np.savez_compressed(a.out, topk_ids=np.concatenate(ids_l), topk_lp=np.concatenate(lp_l),
                        tgt_lp=np.concatenate(tgt_l), tgt_rank=np.concatenate(rank_l), doc_offsets=np.array(off),
                        corpus_hash=chash, n_docs=len(docs), k=K,
                        meta=json.dumps({"server": server_info(), "time": time.strftime("%F %T"),
                                         "wall_s": round(time.time() - t0, 1), "note": a.note}))
    print(f"recorded {len(docs)} docs, {off[-1]} rows, K={K} in {time.time() - t0:.0f}s -> {a.out}")


# ------------------------------------------------------------------------------------------------- compare
def score_doc(ids, ref_ids, ref_lp, ref_tgt, k, fallback):
    """Per-row served logprobs: q_top [R,k] for the reference ids (nan = unknown), q_tgt [R], served argmax [R]."""
    R = len(ids) - 1
    if fallback:
        r = post("/v1/completions", {"model": MODEL, "prompt": ids, "max_tokens": 1, "temperature": 0.0,
                                     "prompt_logprobs": 20})
        rows = rows_of(r["choices"][0]["prompt_logprobs"], ids)
        q_top = np.full((R, k), np.nan)
        for i, row in enumerate(rows):
            for c in range(k):
                v = row.get(int(ref_ids[i, c]))
                if v is not None:
                    q_top[i, c] = v[0]
    else:
        r = generate(ids, {"prompt_logprobs": 1, "prompt_logprob_token_ids": ref_ids[:, :k].tolist()})
        rows = rows_of(r["prompt_logprobs"], ids)
        arr = np.load(io.BytesIO(base64.b64decode(r["prompt_token_id_logprobs"])), allow_pickle=False)
        q_top = arr.astype(np.float64)
        assert q_top.shape == (R, k), (q_top.shape, R, k)
    q_tgt = np.array([row[ids[i + 1]][0] for i, row in enumerate(rows)], np.float64)
    top1 = np.array([min(row.items(), key=lambda kv: kv[1][1] or 1 << 30)[0] for row in rows], np.int64)
    return q_top, q_tgt, top1


def row_metrics(ids, ref_ids, ref_lp, ref_tgt, q_top, q_tgt, srv_top1, k):
    y = np.asarray(ids[1:], np.int64)
    rid = ref_ids[:, :k].astype(np.int64)
    p_top = ref_lp[:, :k].astype(np.float64)
    in_top = (rid == y[:, None]).any(1)
    known = ~np.isnan(q_top)                       # always all-True in exact mode
    pk = np.where(known, np.exp(p_top), 0.0)
    qk = np.where(known, np.exp(np.nan_to_num(q_top, nan=-np.inf)), 0.0)
    kl = (pk * (p_top - np.where(known, q_top, 0.0))).sum(1)
    # the actual next token joins the support when it is outside the reference top-k
    extra = ~in_top
    p_y, q_y = np.exp(ref_tgt.astype(np.float64)), np.exp(q_tgt)
    kl += np.where(extra, p_y * (ref_tgt - q_tgt), 0.0)
    p_tail = 1.0 - pk.sum(1) - np.where(extra, p_y, 0.0)
    q_tail = 1.0 - qk.sum(1) - np.where(extra, q_y, 0.0)
    pt, qt = np.maximum(p_tail, EPS), np.maximum(q_tail, EPS)
    kl += np.where(p_tail > EPS, pt * (np.log(pt) - np.log(qt)), 0.0)
    return {"kl": np.maximum(kl, 0.0), "dlp": np.abs(q_tgt - ref_tgt), "top1": (srv_top1 == rid[:, 0]).astype(np.float64),
            "nll_ref": -ref_tgt.astype(np.float64), "nll_srv": -q_tgt,
            "ref_mass": 1.0 - np.maximum(p_tail, 0.0)}


def cmd_compare(a):
    docs, chash = load_corpus(a.corpus)
    ref = np.load(a.ref)
    if str(ref["corpus_hash"]) != chash:
        sys.exit(f"reference {a.ref} was recorded on a different corpus ({ref['corpus_hash']} != {chash})")
    k = a.k
    if k > int(ref["k"]):
        sys.exit(f"--k {k} > reference K {int(ref['k'])}")
    off = ref["doc_offsets"]
    n_docs = int(ref["n_docs"])
    docs = docs[:n_docs]
    if a.limit_docs:
        docs = docs[:a.limit_docs]
    ref_ids, ref_lp, ref_tgt = ref["topk_ids"], ref["topk_lp"], ref["tgt_lp"]
    t0 = time.time()

    def one(n):
        d = docs[n]
        s, e = off[n], off[n + 1]
        q_top, q_tgt, top1 = score_doc(d["ids"], ref_ids[s:e], ref_lp[s:e], ref_tgt[s:e], k, a.fallback)
        return n, row_metrics(d["ids"], ref_ids[s:e], ref_lp[s:e], ref_tgt[s:e], q_top, q_tgt, top1, k)

    res = {}
    with cf.ThreadPoolExecutor(max(1, a.concurrency)) as ex:
        for n, m in ex.map(one, range(len(docs))):
            res[n] = m
            if not a.quiet:
                print(f"[{n + 1}/{len(docs)}] {docs[n]['id'][:48]:48s} kl={m['kl'].mean():.5f} "
                      f"top1={m['top1'].mean():.4f}  {time.time() - t0:6.1f}s", flush=True)
    cat = {key: np.concatenate([res[n][key] for n in range(len(docs))]).astype(np.float32)
           for key in METRICS + ("ref_mass",)}
    doc_of_row = np.concatenate([np.full(off[n + 1] - off[n], n, np.int32) for n in range(len(docs))])
    role = np.concatenate([np.asarray(d["roles"][1:], np.int8) for d in docs])
    out = a.out or os.path.join(ROOT, "results", "quality", f"{a.label}.npz")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    meta = {"label": a.label, "mode": "fallback" if a.fallback else "exact", "k": k, "corpus_hash": chash,
            "ref": os.path.relpath(os.path.abspath(a.ref), ROOT), "ref_meta": json.loads(str(ref["meta"])),
            "server": server_info(), "concurrency": a.concurrency, "time": time.strftime("%F %T"),
            "wall_s": round(time.time() - t0, 1), "note": a.note,
            "docs": [{"id": d["id"], "slice": d["slice"], "source": d["source"]} for d in docs]}
    np.savez_compressed(out, doc=doc_of_row, role=role, meta=json.dumps(meta), **cat)
    print(f"wrote {out} ({len(doc_of_row)} rows, {time.time() - t0:.0f}s)")
    summ = summarize([load_result(out)])
    print_table(summ, None)


# ------------------------------------------------------------------------------------------------- report
def load_result(path):
    z = np.load(path)
    meta = json.loads(str(z["meta"]))
    r = {"path": path, "meta": meta, "label": meta["label"], "doc": z["doc"], "role": z["role"]}
    for key in METRICS + ("ref_mass",):
        r[key] = z[key].astype(np.float64)
    return r


def groups(r):
    slices = np.array([d["slice"] for d in r["meta"]["docs"]])[r["doc"]]
    g = {"all": np.ones(len(r["doc"]), bool)}
    for s in SLICES:
        g[s] = slices == s
    g["gen"] = np.isin(r["role"], GEN_ROLES)  # model-generated assistant tokens (reasoning, replies, tool calls)
    g["ctx"] = np.isin(r["role"], CTX_ROLES)  # raw text, user turns, tool outputs
    g["sys"] = np.isin(r["role"], SYS_ROLES)  # template system prompt + chat structure tokens (untrained positions)
    return g


def boot_idx(n_docs, B, seed=0):
    return np.random.default_rng(seed).integers(0, n_docs, size=(B, n_docs))


def doc_sums(vals, doc, mask, n_docs):
    s = np.bincount(doc[mask], weights=vals[mask], minlength=n_docs)
    c = np.bincount(doc[mask], minlength=n_docs).astype(np.float64)
    return s, c


def summarize(results, base=None, B=2000):
    r0 = results[0]
    for r in results[1:]:
        for key in ("corpus_hash", "k", "mode"):
            if r["meta"][key] != r0["meta"][key]:
                sys.exit(f"{r['path']}: {key} {r['meta'][key]} != {r0['meta'][key]} ({r0['path']})")
        if len(r["doc"]) != len(r0["doc"]):
            sys.exit(f"{r['path']}: different number of rows")
    n_docs = len(r0["meta"]["docs"])
    idx = boot_idx(n_docs, B)
    g = groups(r0)
    rb = next((r for r in results if r["label"] == base), None) if base else None
    out = []
    for r in results:
        row = {"label": r["label"], "groups": {}}
        for gname, mask in g.items():
            if not mask.any():
                continue
            gm = {"tokens": int(mask.sum()), "ref_mass": float(r["ref_mass"][mask].mean())}
            for m in METRICS:
                s, c = doc_sums(r[m], r0["doc"], mask, n_docs)
                bs = s[idx].sum(1) / np.maximum(c[idx].sum(1), 1)
                gm[m] = (float(s.sum() / c.sum()), *map(float, np.percentile(bs, [2.5, 97.5])))
                if rb is not None and r is not rb:
                    sb, _ = doc_sums(rb[m], r0["doc"], mask, n_docs)
                    ds = s - sb
                    db = ds[idx].sum(1) / np.maximum(c[idx].sum(1), 1)
                    gm["d_" + m] = (float(ds.sum() / c.sum()), *map(float, np.percentile(db, [2.5, 97.5])))
            row["groups"][gname] = gm
        out.append(row)
    return out


def fmt(v, prec, pct=False):
    if pct:
        return f"{100 * v[0]:.{prec}f} [{100 * v[1]:.{prec}f}, {100 * v[2]:.{prec}f}]"
    return f"{v[0]:.{prec}f} [{v[1]:.{prec}f}, {v[2]:.{prec}f}]"


def print_table(summ, base, md=None):
    lines = []
    for gname in GROUPS:
        rows = [s for s in summ if gname in s["groups"]]
        if not rows:
            continue
        g0 = rows[0]["groups"][gname]
        lines.append(f"\n### {gname}  ({g0['tokens']} tokens, reference mass in top-K support {g0['ref_mass']:.4f})\n")
        hdr = "| config | KL(ref‖served) x1e3 | mean abs dlogprob | top-1 agree % | NLL served | NLL ref |"
        if base:
            hdr += f" ΔKL vs {base} x1e3 | Δtop-1 pp | ΔNLL x1e3 |"
        lines.append(hdr)
        lines.append("|" + "---|" * (hdr.count("|") - 1))
        for s in rows:
            gm = s["groups"][gname]
            kl = tuple(1e3 * x for x in gm["kl"])
            line = (f"| {s['label']} | {fmt(kl, 2)} | {fmt(gm['dlp'], 4)} | {fmt(gm['top1'], 2, True)} | "
                    f"{gm['nll_srv'][0]:.4f} | {gm['nll_ref'][0]:.4f} |")
            if base:
                if "d_kl" in gm:
                    dkl = tuple(1e3 * x for x in gm["d_kl"])
                    dn = tuple(1e3 * x for x in gm["d_nll_srv"])
                    line += f" {fmt(dkl, 3)} | {fmt(gm['d_top1'], 2, True)} | {fmt(dn, 2)} |"
                else:
                    line += " (base) | | |"
            lines.append(line)
    text = "\n".join(lines)
    print(text)
    if md:
        with open(md, "w") as f:
            f.write(text + "\n")


def cmd_report(a):
    results = [load_result(p) for p in a.results]
    summ = summarize(results, a.base, a.boot)
    print_table(summ, a.base, a.md)
    if a.json:
        json.dump(summ, open(a.json, "w"), indent=1)


def main():
    global BASE
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("record", help="dump this server's top-K prompt logprobs (reference)")
    p.add_argument("--k", type=int, default=64)
    p.add_argument("--out", required=True)
    p.add_argument("--note", default="")
    p = sub.add_parser("compare", help="score this server against the reference")
    p.add_argument("--ref", default=REF)
    p.add_argument("--k", type=int, default=20, help="reference top-K support (<= server --max-logprobs, default 20)")
    p.add_argument("--label", required=True)
    p.add_argument("--out", default=None, help="default results/quality/LABEL.npz")
    p.add_argument("--fallback", action="store_true", help="/v1/completions top-20 (no --enable-scale-out)")
    p.add_argument("--concurrency", type=int, default=1, help="documents in flight (1 = fixed batch composition)")
    p.add_argument("--note", default="")
    for p in sub.choices.values():
        p.add_argument("--corpus", default=CORPUS)
        p.add_argument("--base-url", default=BASE)
        p.add_argument("--limit-docs", type=int, default=0)
        p.add_argument("--quiet", action="store_true")
    p = sub.add_parser("report", help="table with bootstrap CIs; paired deltas vs --base")
    p.add_argument("results", nargs="+")
    p.add_argument("--base", default=None, help="label of the base config for paired deltas")
    p.add_argument("--boot", type=int, default=2000)
    p.add_argument("--md", default=None)
    p.add_argument("--json", default=None)
    a = ap.parse_args()
    if getattr(a, "base_url", None):
        BASE = a.base_url.rstrip("/")
    {"record": cmd_record, "compare": cmd_compare, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
