"""[gqa_attn] correctness + microbench of the GQA-packed verify kernel vs FA2 (vLLM's build) and FlashInfer.

Run inside the image (one GPU):
  flock /tmp/qwen4-gpu.lock docker run --rm --gpus '"device=0"' -v $PWD/patches/gqa_attn:/gqa:ro \
     -v $HOME/.cache/muse-glimmer:/root/.cache -e TRITON_CACHE_DIR=/root/.cache/triton \
     --entrypoint python3 vllm/vllm-openai:qwen4 /gqa/test_gqa_attn.py [--bench] [--only swa,draft,full]
"""
import argparse
import itertools
import math
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import muse_gqa_attn as ga  # noqa: E402

D = 128
PAGE = 16


def make_case(B, HQ, HK, qlen, ctx, layout, seed=0, dtype=torch.float16, extra_blocks=64):
    """Random paged KV cache (vLLM layouts) + block table with shuffled block ids. ctx = keys before this
    step's queries; seq_len = ctx + qlen."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    seq_lens = torch.tensor([ctx + qlen - (7 * i) % max(1, min(ctx, 13)) for i in range(B)], dtype=torch.int32,
                            device="cuda")
    max_blocks = (int(seq_lens.max()) + PAGE - 1) // PAGE
    nblocks = B * max_blocks + extra_blocks
    perm = torch.randperm(nblocks, generator=g, device="cuda").to(torch.int32)
    bt = perm[: B * max_blocks].view(B, max_blocks).contiguous()
    if layout == "hnd2":  # [blocks, HK, PAGE, 2D] (K|V interleaved per token), FA impl's documented layout
        kv = torch.randn((nblocks, HK, PAGE, 2 * D), generator=g, device="cuda", dtype=dtype)
        k_cache, v_cache = kv.transpose(1, 2).split(D, dim=-1)
    elif layout == "nhd":  # [2, blocks, PAGE, HK, D]
        kv = torch.randn((2, nblocks, PAGE, HK, D), generator=g, device="cuda", dtype=dtype)
        k_cache, v_cache = kv[0], kv[1]
    else:
        raise ValueError(layout)
    T = B * qlen
    q = torch.randn((T, HQ, D), generator=g, device="cuda", dtype=dtype)
    qsl = torch.arange(0, B + 1, dtype=torch.int32, device="cuda") * qlen
    return dict(q=q, k=k_cache, v=v_cache, bt=bt, seq=seq_lens, qsl=qsl, qlen=qlen, B=B, HQ=HQ, HK=HK, kv=kv,
                maxk=int(seq_lens.max()))


def ref_attention(c, scale, window_left, causal):
    """fp32 reference via gathered KV."""
    out = torch.empty_like(c["q"], dtype=torch.float32)
    G = c["HQ"] // c["HK"]
    for b in range(c["B"]):
        L = int(c["seq"][b]); nq = c["qlen"]
        blocks = c["bt"][b, : (L + PAGE - 1) // PAGE].long()
        k = c["k"][blocks].reshape(-1, c["HK"], D)[:L].float()  # [L, HK, D]
        v = c["v"][blocks].reshape(-1, c["HK"], D)[:L].float()
        q = c["q"][b * nq:(b + 1) * nq].float()  # [nq, HQ, D]
        kq = k.repeat_interleave(G, dim=1)  # [L, HQ, D]
        vq = v.repeat_interleave(G, dim=1)
        s = torch.einsum("thd,jhd->htj", q, kq) * scale
        p = torch.arange(L - nq, L, device="cuda")[:, None]
        j = torch.arange(L, device="cuda")[None, :]
        vis = torch.ones((nq, L), dtype=torch.bool, device="cuda")
        if causal:
            vis &= j <= p
        if window_left >= 0:
            vis &= j >= p - window_left
        s = s.masked_fill(~vis[None], float("-inf"))
        a = torch.softmax(s, dim=-1)
        out[b * nq:(b + 1) * nq] = torch.einsum("htj,jhd->thd", a, vq)
    return out


def fa2_attention(c, out, scale, window_left, causal):
    from vllm.vllm_flash_attn import flash_attn_varlen_func
    w = (-1, -1) if window_left < 0 else ((window_left, 0) if causal else (window_left, window_left))
    flash_attn_varlen_func(q=c["q"], k=c["k"], v=c["v"], out=out, cu_seqlens_q=c["qsl"], max_seqlen_q=c["qlen"],
                           seqused_k=c["seq"], max_seqlen_k=c["maxk"], softmax_scale=scale,
                           causal=causal, window_size=list(w), block_table=c["bt"], softcap=0.0, fa_version=2)
    return out


class FIRunner:
    """FlashInfer paged prefill wrapper (what vLLM's decode wrapper runs for q_len_per_req > 1 on sm_86)."""

    def __init__(self, c, scale, window_left, causal):
        import flashinfer
        assert c["kv"].dim() == 5, "FlashInfer runner needs the nhd layout"
        self.ws = torch.empty(256 << 20, dtype=torch.uint8, device="cuda")
        self.w = flashinfer.BatchPrefillWithPagedKVCacheWrapper(self.ws, kv_layout="NHD")
        nb = (c["seq"] + PAGE - 1) // PAGE
        indptr = torch.zeros(c["B"] + 1, dtype=torch.int32, device="cuda")
        indptr[1:] = torch.cumsum(nb, 0)
        indices = torch.cat([c["bt"][b, : int(nb[b])] for b in range(c["B"])])
        last = (c["seq"] - 1) % PAGE + 1
        self.w.plan(c["qsl"], indptr, indices, last.to(torch.int32), c["HQ"], c["HK"], D, PAGE, causal=causal,
                    sm_scale=scale, window_left=window_left, q_data_type=torch.float16,
                    kv_data_type=torch.float16)
        self.c = c

    def __call__(self, out):
        self.w.run(self.c["q"], (self.c["k"], self.c["v"]), out=out)
        return out


def check(only):
    torch.manual_seed(0)
    scale = 1.0 / math.sqrt(D)
    worst = 0.0
    cases = []
    for kind, (HQ, HK, wl, causal) in {
        "swa": (16, 1, 2047, True), "swa1g": (32, 2, 2047, True),
        "draft": (16, 4, 2047, False), "draft1g": (32, 8, 2047, False),
        "full": (16, 1, -1, True), "full1g": (32, 2, -1, True),
    }.items():
        if only and kind.rstrip("1g") not in only:
            continue
        for B, qlen, ctx, layout in itertools.product((1, 3), (1, 8, 11), (5, 200, 2040, 2100, 5000), ("hnd2", "nhd")):
            cases.append((kind, HQ, HK, wl, causal, B, qlen, ctx, layout))
    for kind, HQ, HK, wl, causal, B, qlen, ctx, layout in cases:
        c = make_case(B, HQ, HK, qlen, ctx, layout, seed=B * 1000 + ctx + qlen)
        ref = ref_attention(c, scale, wl, causal)
        o1 = torch.empty_like(c["q"])
        ga.gqa_paged_attention(c["q"], c["k"], c["v"], o1, c["qsl"], c["seq"], c["bt"], qlen, scale, wl, causal)
        o_fa = fa2_attention(c, torch.empty_like(c["q"]), scale, wl, causal)
        e1 = (o1.float() - ref).abs().max().item()
        ef = (o_fa.float() - ref).abs().max().item()
        cfgs = [(32, 32, 1, 4, 1), (128, 64, 8, 8, 2), (64, 32, 32, 4, 3, 4)]
        ex = []
        for cfg in cfgs:
            o2 = torch.empty_like(c["q"])
            ga.gqa_paged_attention(c["q"], c["k"], c["v"], o2, c["qsl"], c["seq"], c["bt"], qlen, scale, wl,
                                   causal, cfg=cfg)
            ex.append((o2.float() - ref).abs().max().item())
        bad = max([e1] + ex) > max(4 * ef, 2e-3) or not torch.isfinite(o1).all()
        worst = max(worst, e1 / max(ef, 1e-6))
        if bad or ctx in (2100,) and B == 3 and qlen == 8:
            print(f"{'BAD ' if bad else ''}{kind:7s} B={B} q={qlen:2d} ctx={ctx:5d} {layout}: gqa {e1:.2e} "
                  f"(cfgs {' '.join(f'{x:.1e}' for x in ex)}) fa2 {ef:.2e}", flush=True)
        assert not bad
    print(f"correctness OK ({len(cases)} cases); max err ratio gqa/fa2 = {worst:.2f}", flush=True)


def bench_graph(fn, flush, iters=20):
    """Per-call time of fn inside a CUDA graph with an L2 flush between calls (flush time subtracted)."""
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2):
            fn(); flush()
    torch.cuda.current_stream().wait_stream(s)
    ga_, gb = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
    with torch.cuda.graph(ga_):
        for _ in range(iters):
            flush()
    with torch.cuda.graph(gb):
        for _ in range(iters):
            flush(); fn()
    ts = []
    for g in (ga_, gb):
        g.replay(); torch.cuda.synchronize()
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        best = 1e9
        for _ in range(5):
            e0.record(); g.replay(); e1.record(); torch.cuda.synchronize()
            best = min(best, e0.elapsed_time(e1))
        ts.append(best)
    return (ts[1] - ts[0]) / iters * 1000.0  # us


def bench(only, ctxs, qlens, sweep):
    scale = 1.0 / math.sqrt(D)
    buf = torch.empty(32 << 20, dtype=torch.uint8, device="cuda")
    flush = lambda: buf.fill_(1)
    kinds = {
        "swa": (16, 1, 2047, True), "swa1g": (32, 2, 2047, True),
        "draft": (16, 4, 2047, False), "draft1g": (32, 8, 2047, False),
        "full": (16, 1, -1, True), "full1g": (32, 2, -1, True),
    }
    for kind, (HQ, HK, wl, causal) in kinds.items():
        if only and kind.rstrip("1g") not in only:
            continue
        for qlen in qlens:
            for ctx in ctxs:
                if kind.startswith("full") is False and ctx > 16384:
                    continue
                c = make_case(1, HQ, HK, qlen, ctx, "nhd", extra_blocks=8)
                out = torch.empty_like(c["q"])
                t_fa = bench_graph(lambda: fa2_attention(c, out, scale, wl, causal), flush)
                try:
                    fi = FIRunner(c, scale, wl, causal)
                    t_fi = bench_graph(lambda: fi(out), flush)
                except Exception as e:  # noqa: BLE001
                    t_fi = float("nan"); print("FI failed", repr(e)[:200])
                base = ga._CFG[ga.kind_of(wl, causal)]
                t_g = bench_graph(lambda: ga.gqa_paged_attention(c["q"], c["k"], c["v"], out, c["qsl"], c["seq"],
                                                                 c["bt"], qlen, scale, wl, causal), flush)
                line = f"{kind:7s} q={qlen:2d} ctx={ctx:6d}: fa2 {t_fa:7.1f}  flashinfer {t_fi:7.1f}  gqa {t_g:7.1f} us {base}"
                if sweep:
                    res = []
                    for BM, BN, SPL, nw, nst, mt in itertools.product(SW["bm"], SW["bn"], sweep, SW["w"], SW["st"],
                                                                      SW["mt"]):
                        if BM * BN > 128 * 128 or (BM == 32 and nw == 8):
                            continue
                        cfg = (BM, BN, SPL, nw, nst, mt)
                        try:
                            t = bench_graph(lambda: ga.gqa_paged_attention(
                                c["q"], c["k"], c["v"], out, c["qsl"], c["seq"], c["bt"], qlen, scale, wl, causal,
                                cfg=cfg), flush, iters=10)
                        except Exception as e:  # noqa: BLE001
                            continue
                        res.append((t, cfg))
                    res.sort()
                    line += "  best " + "  ".join(f"{t:.1f}{cfg}" for t, cfg in res[:4])
                print(line, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--no-check", action="store_true")
    ap.add_argument("--only", default="")
    ap.add_argument("--ctxs", default="200,2048,8192,16384,65536,131072")
    ap.add_argument("--qlens", default="8")
    ap.add_argument("--sweep", default="", help="comma list of SPLITS values to sweep configs over")
    ap.add_argument("--sw-bm", default="32,64,128")
    ap.add_argument("--sw-bn", default="32,64,128")
    ap.add_argument("--sw-w", default="4,8")
    ap.add_argument("--sw-st", default="1,2,3")
    ap.add_argument("--sw-mt", default="1")
    a = ap.parse_args()
    SW = {k: [int(x) for x in getattr(a, "sw_" + k).split(",")] for k in ("bm", "bn", "w", "st", "mt")}
    only = [x for x in a.only.split(",") if x]
    if not a.no_check:
        check(only)
    if a.bench:
        bench(only, [int(x) for x in a.ctxs.split(",")], [int(x) for x in a.qlens.split(",")],
              [int(x) for x in a.sweep.split(",") if x])
