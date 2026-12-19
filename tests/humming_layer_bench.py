#!/usr/bin/env python3
"""Accuracy + speed of humming GEMM variants on Muse Glimmer's fractional_q4 weights (one GPU).

Variants (all keep Meta's trained 4-bit codes):
  A   bf16 activations, fp zero point = -offset (bf16 in-kernel: (q - zp) * s)
  B   fp16 activations, fp zero point (fp16 scale/offset exact)
  C   bf16 activations, integer zp = -round(offset) + exact fractional correction  y += (sum_g x) @ (frac * s)^T
  C8  int8 dynamic per-token activations (Meta's trained INT8a), integer zp + fractional correction
Reference: fp32 GEMM with Meta's exact dequant (bf16 trained values), x in bf16 (C8 also vs int8-quantized x).
usage: humming_layer_bench.py [--real FILE NAME] [--shapes ...]
"""
import argparse, time
import torch
from humming.layer import HummingLayer

GS = 256


def meta_quant(w):  # Meta's formula (qat_quantization_spec.json)
    n, k = w.shape
    g = w.float().view(n, k // GS, GS)
    lo, hi = g.amin(-1), g.amax(-1)
    span = torch.where(hi - lo > 0, hi - lo, hi.abs())
    s = (span / 15.0).clamp_min(2 ** -24).half()
    off = (lo / s.float()).half()
    q = torch.round(g / s.float()[..., None] - off.float()[..., None]).clamp(0, 15).to(torch.uint8).view(n, k)
    return q, s, off


def dequant(q, s, off):
    n, k = q.shape
    return ((q.float().view(n, k // GS, GS) + off.float()[..., None]) * s.float()[..., None]).view(n, k)


def pack(q):
    n, k = q.shape
    pk = (q[:, 0::2] | (q[:, 1::2] << 4)).contiguous()
    return pk.view(torch.int32)


def make_layer(n, k, dtype, zp_float, a_int8):
    wc = {"dtype": "uint4", "group_size": GS, "has_zero_point": True, "is_fp_zero_point": zp_float}
    ic = {"dtype": "int8"} if a_int8 else None
    return HummingLayer(shape_n=n, shape_k=k, weight_config=wc, input_config=ic, torch_dtype=dtype)


def pack_int_zp(zp):  # [N, G] ints 0..15 -> humming int zp layout [N*4/32, G] int32 packed along N
    n, g = zp.shape
    z = zp.to(torch.int32).t().contiguous()  # [G, N]
    z = z.view(g, n // 8, 8)
    out = torch.zeros(g, n // 8, dtype=torch.int32, device=zp.device)
    for i in range(8):
        out |= (z[..., i] & 0xF) << (4 * i)
    return out.t().contiguous()  # [N/8, G]


def build(variant, q, s, off):
    n, k = q.shape
    dev = q.device
    if variant in ("A", "B"):
        dt = torch.bfloat16 if variant == "A" else torch.float16
        L = make_layer(n, k, dt, True, False).to(dev)
        L.load_from_tensors({"weight": pack(q), "weight_scale": s.to(dt), "zero_point": (-off).to(dt)})
        corr = None
    else:
        dt = torch.bfloat16
        zi = (-off.float()).round()
        ok = (zi >= 0) & (zi <= 15)
        zi = zi.clamp(0, 15)
        frac = off.float() + zi  # w = (q - zi + frac) * s
        L = make_layer(n, k, dt, False, variant == "C8").to(dev)
        L.load_from_tensors({"weight": pack(q), "weight_scale": s.to(dt), "zero_point": pack_int_zp(zi)})
        corr = (frac * s.float()).t().contiguous()  # [G, N] fp32
        if not bool(ok.all()):
            print(f"  note: {int((~ok).sum())} groups have integer zp outside 0..15 (clamped; frac absorbs)")
    L.transform()
    return L, dt, corr


def run(L, dt, corr, x):
    y = L(x.to(dt))
    if corr is not None:
        m, k = x.shape
        gs = x.float().view(m, k // GS, GS).sum(-1)
        y = (y.float() + gs @ corr).to(dt)
    return y


def q8(x):  # Meta: per-token symmetric int8, fp16 scale, rtne
    sc = (x.float().abs().amax(-1, keepdim=True) / 127.0).clamp_min(2 ** -24).half().float()
    return (torch.round(x.float() / sc).clamp(-127, 127) * sc)


def rel(a, b):
    return ((a.float() - b.float()).pow(2).mean().sqrt() / b.float().pow(2).mean().sqrt()).item()


def timeit(fn, iters=50):
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    st, en = torch.cuda.Event(True), torch.cuda.Event(True)
    st.record()
    for _ in range(iters):
        fn()
    en.record(); torch.cuda.synchronize()
    return st.elapsed_time(en) / iters * 1000  # us


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", nargs=2, metavar=("FILE", "MODULE"), action="append", default=[])
    ap.add_argument("--variants", default="A,B,C,C8")
    ap.add_argument("--ms", default="1,8,16,2048,8192")
    ap.add_argument("--speed-shapes", default="2304x6656,2048x6656,6656x2048,19968x6656,6656x9984")
    a = ap.parse_args()
    torch.manual_seed(0)
    dev = "cuda"
    cases = []
    for f, mname in a.real:
        from safetensors import safe_open
        with safe_open(f, "pt") as h:
            pk = h.get_tensor(mname + ".weight_packed").to(dev)
            s = h.get_tensor(mname + ".weight_scale").to(dev)
            off = h.get_tensor(mname + ".weight_offset").to(dev)
        q = torch.stack([pk & 0xF, pk >> 4], -1).reshape(pk.shape[0], -1)
        cases.append((mname, q, s, off))
    if not cases:
        w = torch.randn(4096, 6656, device=dev) * 0.02
        w[:, ::97] *= 6  # some outlier columns
        cases.append(("synthetic 4096x6656", *meta_quant(w)))
    variants = a.variants.split(",")
    print("== accuracy (rel RMS vs fp32 exact-dequant reference; M=64 tokens, x ~ N(0,1) w/ outlier channels)")
    for name, q, s, off in cases:
        n, k = q.shape
        W = dequant(q, s, off).to(torch.bfloat16).float()  # trained bf16 values
        x = torch.randn(64, k, device=dev)
        x[:, ::131] *= 20
        x = x.to(torch.bfloat16)
        ref = x.float() @ W.t()
        ref8 = q8(x) @ W.t()
        floor = rel((x @ W.to(torch.bfloat16).t()), ref)
        print(f"{name} [{n}x{k}]  bf16 torch GEMM floor {floor:.2e}   int8-x vs bf16-x {rel(ref8, ref):.2e}")
        for v in variants:
            L, dt, corr = build(v, q, s, off)
            y = run(L, dt, corr, x)
            extra = f"  vs int8-x ref {rel(y, ref8):.2e}" if v == "C8" else ""
            print(f"   {v:3s} rel err {rel(y, ref):.2e}{extra}")
            del L
    print("== speed (us per GEMM, CUDA events, no graphs; C/C8 include the torch correction)")
    print("shape(NxK)      M  " + "  ".join(f"{v:>8s}" for v in variants) + "   torch-bf16")
    for sh in a.speed_shapes.split(","):
        n, k = map(int, sh.split("x"))
        w = torch.randn(n, k, device=dev) * 0.02
        q, s, off = meta_quant(w)
        Ls = {v: build(v, q, s, off) for v in variants}
        Wb = dequant(q, s, off).to(torch.bfloat16)
        for m in map(int, a.ms.split(",")):
            x = torch.randn(m, k, device=dev, dtype=torch.bfloat16)
            row = []
            for v in variants:
                L, dt, corr = Ls[v]
                xx = x.to(dt)
                row.append(timeit(lambda: run(L, dt, corr, xx)))
            tb = timeit(lambda: x @ Wb.t())
            print(f"{sh:13s} {m:5d}  " + "  ".join(f"{t:8.1f}" for t in row) + f"   {tb:8.1f}")
        del Ls


if __name__ == "__main__":
    main()
