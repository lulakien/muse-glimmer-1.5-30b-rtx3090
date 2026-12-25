#!/usr/bin/env python3
"""[had8] kernel check + microbench, one GPU: tests/w4a8_run.sh "python3 tests/had8_bench.py"
exact: expanded weights vs a torch reference; error of each path vs the fp32 GEMM of the exact weights; speed."""
import sys
sys.path[:0] = ["/w/tests", "/w/patches/had8"]
import torch
import vllm._custom_ops  # noqa: F401  (registers cutlass_scaled_mm)
import w4a8_bench as B
import muse_had8 as H

SHAPES = sys.argv[1] if len(sys.argv) > 1 else B.TP2
MS = [int(m) for m in (sys.argv[2] if len(sys.argv) > 2 else "640,768,2048").split(",")]
T = 0


def had(v):
    h = torch.ones(1, 1, device="cuda", dtype=torch.float64)
    while h.shape[0] < 128:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return (v.double().view(v.shape[0], -1, 128) @ h).view(v.shape)


print("|shape|M|fp16 us|had8 us|quant|gemm|TOPS|expand us (once per layer)|\n|---|---|---|---|---|---|---|---|")
errs = []
for sh in SHAPES.split(","):
    n, k = map(int, sh.split("x"))
    q, s, off = B.synth(n, k)
    L = B.Layer("fp16", q, s, off)
    w, ws, zp = (L.t[x] for x in ("weight", "weight_scale", "zero_point"))
    mx = H.weight_scale(w, ws, zp, n, k)
    inv, wsc = 127.0 / mx, (mx / 127.0).view(-1, 1)
    w8 = torch.empty(n * k, dtype=torch.int8, device="cuda")
    H.expand(w, ws, zp, inv, w8, n, k)
    r = 256
    exact = B.dequant(q[:r], s[:r], off[:r])
    wh = had(exact)
    ref = torch.round(wh / wsc[:r].double())
    d = (w8.view(n, k)[:r].double() - ref).abs()
    assert torch.allclose(mx[:r].double(), wh.abs().amax(1), rtol=1e-4), "scale"
    te = B.timeit(lambda: H.expand(w, ws, zp, inv, w8, n, k))
    for m in MS:
        x = B.synth_x(m, k)
        qx, sc = H.quant(x)
        xh = had(x)
        dx = (qx.double() - torch.round(xh / (sc.double() * 128))).abs()
        t16 = B.timeit(lambda: L(x))
        tq = B.timeit(lambda: H.quant(x))
        tg = B.timeit(lambda: H.gemm(qx, sc, w8, wsc, n, k))
        print(f"|{sh}|{m}|{t16:.0f}|{tq+tg:.0f}|{tq:.0f}|{tg:.0f}|{2*m*n*k/tg/1e6:.0f}|{te:.0f}|", flush=True)
    for name, x in (("outliers", B.synth_x(256, k)), ("gauss", torch.randn(256, k, device="cuda").half())):
        y = x.float() @ exact.t()
        qx, sc = H.quant(x)
        y8 = H.gemm(qx, sc, w8, wsc, n, k)[:, :r]
        errs.append(f"{sh} {name}: had8 {B.rel(y8, y):.2e}  fp16 {B.rel(L(x)[:, :r], y):.2e}  "
                    f"int8 act only (Meta spec) {B.rel(B.q8_meta(x) @ exact.t(), y):.2e}")
    errs.append(f"{sh} int8 codes off by one vs reference: w {(d > 0).double().mean():.1e} (max {d.max():.0f}), "
                f"x {(dx > 0).double().mean():.1e} (max {dx.max():.0f})")
print("\n".join(errs))
