#!/usr/bin/env python3
"""[draftopt kproj] accuracy + speed of quantizing the DFlash-2 drafter's grouped-conv kernel_projection
([1664, 6656], bf16 in Meta's QAT drafter, served as fp16 cuBLAS GEMMs) with humming's own RTN quantizer
(HummingWeightSchema.quant_tensor = exactly what the server's online quant does at load).

usage (one GPU, inside the pinned image):
  python3 test_kproj.py --ckpt /d/model-00001.safetensors [--variants int8c,int4g256,...] [--layers 0,2,4]
Reports, per variant: rel RMS error of the projection output vs fp32 (realistic inputs: RMS-normed N(0,1) rows
times the layer's norm weight), rel error of the resulting conv coefficients (base_kernel + delta), and us per
GEMM at M = 8 / 16 / 32 (one draft pass = num_reqs * (k+1) rows) vs the fp16 torch GEMM served today.
"""
import argparse

import torch
import torch.nn.functional as F
from humming.layer import HummingLayer
from safetensors import safe_open

VARIANTS = {
    "int8c": {"dtype": "uint8", "group_size": 0, "has_zero_point": True, "is_fp_zero_point": True},
    "int8c_izp": {"dtype": "uint8", "group_size": 0, "has_zero_point": True, "is_fp_zero_point": False},
    "int8g256": {"dtype": "uint8", "group_size": 256, "has_zero_point": True, "is_fp_zero_point": True},
    "int4g256": {"dtype": "uint4", "group_size": 256, "has_zero_point": True, "is_fp_zero_point": True},
    "int4g128": {"dtype": "uint4", "group_size": 128, "has_zero_point": True, "is_fp_zero_point": True},
    "int4g64": {"dtype": "uint4", "group_size": 64, "has_zero_point": True, "is_fp_zero_point": True},
}


def rel(a, b):
    return ((a.float() - b.float()).pow(2).mean().sqrt() / b.float().pow(2).mean().sqrt()).item()


def timeit(fn, iters=200):
    for _ in range(10):
        fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(20):
            fn()
    for _ in range(3):
        g.replay()
    torch.cuda.synchronize()
    st, en = torch.cuda.Event(True), torch.cuda.Event(True)
    st.record()
    for _ in range(iters // 20):
        g.replay()
    en.record()
    torch.cuda.synchronize()
    return st.elapsed_time(en) / (iters // 20 * 20) * 1000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--variants", default="int8c,int8c_izp,int8g256,int4g256,int4g128,int4g64")
    ap.add_argument("--layers", default="0,1,2,3,4")
    ap.add_argument("--ms", default="8,16,32")
    a = ap.parse_args()
    torch.manual_seed(0)
    dev = "cuda"
    mats = []
    with safe_open(a.ckpt, "pt") as h:
        for li in map(int, a.layers.split(",")):
            for conv, norm in (("attention_conv", "input_layernorm"), ("mlp_conv", "post_attention_layernorm")):
                w = h.get_tensor(f"layers.{li}.{conv}.kernel_projection.weight").to(dev)
                base = h.get_tensor(f"layers.{li}.{conv}.base_kernel").to(dev)
                nw = h.get_tensor(f"layers.{li}.{norm}.weight").to(dev)
                mats.append((f"L{li}.{conv}", w, base, nw))
    n, k = mats[0][1].shape
    print(f"{len(mats)} matrices [{n}x{k}] bf16; |w| max {max(m[1].abs().max().item() for m in mats):.3g}")
    variants = [v for v in a.variants.split(",") if v]
    errs = {v: [] for v in ["fp16"] + variants}
    cerrs = {v: [] for v in ["fp16"] + variants}
    layers = {}
    for name, w, base, nw in mats:
        x = torch.randn(256, k, device=dev)
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5) * nw.float()
        xh = x.half()
        ref = xh.float() @ w.float().t()  # served activations are fp16
        taps = base.shape[1]
        groups = n // (2 * taps)
        # coefficients as the conv uses them: base_kernel[side, tap, ch] + delta[side, tap, group(ch)]
        def coeff(proj):
            d = proj.float().view(-1, 2, taps, groups)
            return base.float()[None, :, :, : groups * 16].view(1, 2, taps, groups, 16) + d[..., None]
        cref = coeff(ref)
        y16 = F.linear(xh, w.half())
        errs["fp16"].append(rel(y16, ref))
        cerrs["fp16"].append(rel(coeff(y16), cref))
        for v in variants:
            try:
                L = HummingLayer(shape_n=n, shape_k=k, weight_config=dict(VARIANTS[v]), torch_dtype=torch.float16,
                                 pad_n_to_multiple=256, pad_k_to_multiple=128).to(dev)
                L.load_from_unquantized(w)
                L.transform()
                y = L(xh)
            except Exception as e:  # unsupported schema on sm86 etc.
                print(f"  {v}: FAILED {type(e).__name__}: {str(e)[:200]}")
                variants.remove(v)
                continue
            errs[v].append(rel(y, ref))
            cerrs[v].append(rel(coeff(y), cref))
            layers[v] = L
    print("\n| variant | proj rel err (mean / max over matrices) | coeff rel err (mean / max) |")
    print("|---|---|---|")
    for v in ["fp16"] + variants:
        e, c = errs[v], cerrs[v]
        print(f"| {v} | {sum(e) / len(e):.2e} / {max(e):.2e} | {sum(c) / len(c):.2e} / {max(c):.2e} |")
    w = mats[0][1]
    wh = w.half()
    print("\n| M | fp16 torch | " + " | ".join(variants) + " |  (us per GEMM, CUDA graph replay)")
    print("|---" * (len(variants) + 2) + "|")
    for m in map(int, a.ms.split(",")):
        x = torch.randn(m, k, device=dev, dtype=torch.float16)
        row = [timeit(lambda: F.linear(x, wh))]
        for v in variants:
            L = layers[v]
            row.append(timeit(lambda: L(x)))
        print(f"| {m} | " + " | ".join(f"{t:.1f}" for t in row) + " |")


if __name__ == "__main__":
    main()
