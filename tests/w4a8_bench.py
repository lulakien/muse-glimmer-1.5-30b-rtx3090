#!/usr/bin/env python3
"""W4A8 (INT8 activation) prefill microbench for Muse Glimmer's fractional_q4 weights, one GPU.

Run through tests/w4a8_run.sh (mounts the w4a8 overlay's humming files: LayerConfig.use_f16_weight_layout and the
patched B loaders). Variants (all keep Meta's trained 4-bit codes, gs256, fp16 s and off; w = (q + off) * s):
  fp16     current default: fp16 activations, fp zero point zp = -off (humming W4A16)
  v8       int8 activations (Meta-spec quantizer, K-permuted), int8 kernel reading the fp16 kernel's weight tensor
           (no copy), integer zp zi = round(-off), correction y += sx * gsum(qx) @ ((zi - zp) * s)^T
  v8n      same without an in-kernel zero point (fixed uint4 offset 8), correction coefficient (8 - zp) * s
  i8 / i8n humming's stock int8 kernels on their own (repacked) weight layout, same quantizer/correction
  *_is     stock int8 with humming's default integer weight scales (round(s / (max s / 1024)), lossy)
Reference: fp32 GEMM of the exactly dequantized weights with (a) fp16 x, (b) Meta-spec int8-quantized x.
(v1 of this script, stock kernels only: results/w4a8/w4a8_bench_v1.py.bak)
"""
import argparse
import itertools
import json
import sys

sys.path.append("/w/patches/w4a8")  # muse_w4a8 is also mounted into site-packages
import torch  # noqa: E402
import humming.transform as HT  # noqa: E402
from humming import dtypes  # noqa: E402
from humming.forward import humming_forward  # noqa: E402
from humming.schema import HummingInputSchema, HummingWeightSchema  # noqa: E402
from humming.transform import prepare_and_transform_humming_tensors  # noqa: E402
from humming.tune import get_heuristics_config  # noqa: E402

import muse_w4a8 as W  # noqa: E402

GS = 256
DEV = "cuda"
TP2 = "2304x6656,2048x6656,6656x2048,19968x6656,6656x9984"
TP1 = "4608x6656,4096x6656,6656x4096,39936x6656,6656x19968"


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
    return (q[:, 0::2] | (q[:, 1::2] << 4)).contiguous().view(torch.int32)


def pack_int_zp(zp):  # [N, G] ints 0..15 -> humming int zp [N/8, G] int32, packed along N
    n, g = zp.shape
    z = zp.to(torch.int32).t().contiguous().view(g, n // 8, 8)
    out = torch.zeros(g, n // 8, dtype=torch.int32, device=zp.device)
    for i in range(8):
        out |= (z[..., i] & 0xF) << (4 * i)
    return out.t().contiguous()


def q8_meta(x):  # reference Meta-spec quantize -> dequantized fp32 x
    sc = (x.float().abs().amax(-1, keepdim=True) / 127.0).clamp_min(2 ** -24).half().float()
    return torch.round(x.float() / sc).clamp(-127, 127) * sc


def _prepare(t, n, k, ws, ins, int_scale):
    orig = HT.LayerConfig

    def patched(**kw):
        kw.setdefault("use_int_weight_scale", int_scale)
        return orig(**kw)
    HT.LayerConfig = patched
    try:
        return prepare_and_transform_humming_tensors(t, n, k, ws, ins, pad_n_to_multiple=256, pad_k_to_multiple=128,
                                                     torch_dtype=torch.float16, device=DEV)
    finally:
        HT.LayerConfig = orig


class Layer:
    """mode: fp16 | v8 | v8n | i8 | i8n | i8_is | i8n_is"""

    def __init__(self, mode, q, s, off, base=None):
        n, k = q.shape
        self.mode, self.n, self.k = mode, n, k
        self.locks = torch.zeros(2048, dtype=torch.int32, device=DEV)
        zp_f = (-off.float()).half()
        if mode in ("fp16", "v8", "v8n"):
            if base is None:
                ws = HummingWeightSchema(b_dtype=dtypes.uint4, bs_dtype=dtypes.float16, weight_scale_group_size=GS,
                                         has_zero_point=True, is_fp_zero_point=True)
                base = _prepare({"weight": pack(q), "weight_scale": s.half(), "zero_point": zp_f}, n, k, ws,
                                HummingInputSchema(a_dtype=dtypes.float16), None)
            self.base = base
            fcfg, ft = base
            if mode == "fp16":
                self.cfg, self.t, self.corr, self.permute = fcfg, ft, None, False
                return
            has_zp = mode == "v8"
            self.cfg = W.make_int8_config(fcfg, has_zp)
            self.t = {"weight": ft["weight"].view(fcfg.shape_k // 32, fcfg.shape_n * 4),
                      "weight_scale": ft["weight_scale"]}
            if has_zp:
                zi, self.t["zero_point"] = W.int_zero_point(zp_f)
                frac = zi.float() - zp_f.float()
            else:
                frac = 8.0 - zp_f.float()
            self.permute = True
        else:
            int_scale = mode.endswith("_is")
            has_zp = mode.removesuffix("_is") == "i8"
            ins = HummingInputSchema(a_dtype=dtypes.int8)
            t = {"weight": pack(q), "weight_scale": s.half()}
            if has_zp:
                zi = zp_f.float().round().clamp(0, 15)
                ws = HummingWeightSchema(b_dtype=dtypes.uint4, bs_dtype=dtypes.float16, weight_scale_group_size=GS,
                                         has_zero_point=True, is_fp_zero_point=False)
                t["zero_point"] = pack_int_zp(zi)
                frac = zi - zp_f.float()
            else:
                ws = HummingWeightSchema(b_dtype=dtypes.uint4, bs_dtype=dtypes.float16, weight_scale_group_size=GS)
                frac = 8.0 - zp_f.float()
            self.cfg, self.t = _prepare(t, n, k, ws, ins, int_scale)
            self.permute = False
        self.corr = (frac * s.float()).t().contiguous()  # [G, N] fp32

    def gemm(self, x, input_scale=None, tuning=None):
        return humming_forward(self.cfg, inputs=x, weight=self.t["weight"], weight_scale=self.t["weight_scale"],
                               zero_point=self.t.get("zero_point"), weight_scale_2=self.t.get("weight_scale_2"),
                               input_scale=input_scale, locks=self.locks, tuning_config=tuning)

    def __call__(self, x, tuning=None):  # x fp16 [M, K]
        if self.corr is None:
            return self.gemm(x, tuning=tuning)
        q, gs, s = W.quant_rows(x, self.permute)
        y = self.gemm(q, input_scale=s.view(-1, 1), tuning=tuning)
        return W.correct_(y, gs, self.corr)

    def heur(self, m):
        return get_heuristics_config(self.cfg, m)


def rel(a, b):
    return ((a.float() - b.float()).pow(2).mean().sqrt() / b.float().pow(2).mean().sqrt()).item()


def timeit(fn, iters=None, budget_ms=300.0):
    fn()
    torch.cuda.synchronize()
    st, en = torch.cuda.Event(True), torch.cuda.Event(True)
    st.record()
    fn()
    en.record()
    torch.cuda.synchronize()
    one = st.elapsed_time(en)
    n = iters or max(3, min(100, int(budget_ms / max(one, 1e-3))))
    for _ in range(2):
        fn()
    st.record()
    for _ in range(n):
        fn()
    en.record()
    torch.cuda.synchronize()
    return st.elapsed_time(en) / n * 1000.0  # us


def synth(n, k, seed=0):
    g = torch.Generator(device=DEV).manual_seed(seed)
    w = torch.randn(n, k, device=DEV, generator=g) * 0.02
    w[:, ::97] *= 6
    return meta_quant(w)


def synth_x(m, k, seed=1):
    g = torch.Generator(device=DEV).manual_seed(seed)
    x = torch.randn(m, k, device=DEV, generator=g)
    x[:, ::131] *= 20
    return x.half()


def load_real(f, mname):
    from safetensors import safe_open
    with safe_open(f, "pt") as h:
        pk = h.get_tensor(mname + ".weight_packed").to(DEV)
        s = h.get_tensor(mname + ".weight_scale").to(DEV)
        off = h.get_tensor(mname + ".weight_offset").to(DEV)
    q = torch.stack([pk & 0xF, pk >> 4], -1).reshape(pk.shape[0], -1)
    return q, s, off


# --------------------------------------------------------------------------------------------- experiments
def check_variant(shapes, ms=(64, 640, 2048)):
    """v8 (fp16 layout, permuted x) must equal stock i8 (repacked layout) bit for bit with the same tile config."""
    print("== variant check: int8 kernel on the fp16 layout vs humming's int8 layout (same tuning config)")
    ok = True
    for sh in shapes:
        n, k = map(int, sh.split("x"))
        q, s, off = synth(n, k)
        for va, vb in (("v8", "i8"), ("v8n", "i8n")):
            A, B = Layer(va, q, s, off), Layer(vb, q, s, off)
            for m in ms:
                x = synth_x(m, k)
                qa, gsa, sa = W.quant_rows(x, True)
                qb, gsb, sb = W.quant_rows(x, False)
                assert torch.equal(qa, qb[:, W.kernel_perm(k, DEV)]) and torch.equal(gsa, gsb) and torch.equal(sa, sb)
                h = A.heur(m)
                cfgs = [h]
                for wm, wn in ((64, 32), (32, 64)):
                    c = dict(h)
                    c.update(block_shape=(64, 256, 128), warp_shape=(wm, wn, 128))
                    cfgs.append(c)
                for c in cfgs:
                    ya = A.gemm(qa, sa.view(-1, 1), tuning=c)
                    yb = B.gemm(qb, sb.view(-1, 1), tuning=c)
                    same = torch.equal(ya, yb)
                    ok &= same
                    print(f"  {sh} M={m} {va} vs {vb} block={c['block_shape']} warp={c['warp_shape']}: "
                          f"{'bitwise equal' if same else 'DIFF rel %.2e' % rel(ya, yb)}", flush=True)
            # the vLLM overlay rebuilds the int zp and the correction from the fp16 kernel's transformed tensors
            fcfg, ft = A.base
            zp_f = (-off.float()).half()
            same_zp = torch.equal(W.untransform_cols(ft["zero_point"]).t(), zp_f)
            same_s = torch.equal(W.untransform_cols(ft["weight_scale"]).t(), s.half())
            x = synth_x(640, k)
            qa, gsa, sa = W.quant_rows(x, True)
            y0 = A.gemm(qa, sa.view(-1, 1))
            y1 = W.correct_(y0.clone(), gsa, A.corr)
            y2 = W.correct_tf_(y0.clone(), gsa, ft["weight_scale"], ft["zero_point"], va == "v8")
            same_c = torch.equal(y1, y2)
            ok &= same_zp and same_s and same_c
            print(f"  {sh} {va}: untransformed zp/scale equal {same_zp}/{same_s}, correction from transformed "
                  f"tensors {'bitwise equal' if same_c else 'DIFF rel %.2e' % rel(y1, y2)}", flush=True)
            del A, B
    print("  variant check:", "PASS" if ok else "FAIL")


def accuracy(cases, ms=(64,), variants=("fp16", "v8", "v8n", "i8_is")):
    print("== accuracy (rel RMS). ref_a: fp32 exact-dequant GEMM, fp16 x; ref_b: same with Meta-spec int8 x")
    for name, q, s, off in cases:
        n, k = q.shape
        Wd = dequant(q, s, off)
        base = None
        Ls = {}
        for v in variants:
            Ls[v] = Layer(v, q, s, off, base)
            base = getattr(Ls[v], "base", base)
        for m in ms:
            x = synth_x(m, k)
            ref_a = x.float() @ Wd.t()
            ref_b = q8_meta(x) @ Wd.t()
            line = f"  {name} [{n}x{k}] M={m}: int8-x vs fp16-x {rel(ref_b, ref_a):.2e} |"
            for v, L in Ls.items():
                y = L(x)
                line += f" {v}: vs_a {rel(y, ref_a):.2e} vs_b {rel(y, ref_b):.2e} |"
            print(line, flush=True)
        del Ls


def speed(shapes, ms, variants=("fp16", "v8", "v8n"), tiles=None):
    print("== speed (us; CUDA events). v8*: quant + gemm + correction; (gemm) = int8 kernel alone")
    print(f"{'shape':>12s} {'M':>5s} " + " ".join(f"{v:>9s}" for v in variants) +
          "   v8 gemm  v8n gemm  quant   corr   speedup v8/v8n")
    rows = []
    for sh in shapes:
        n, k = map(int, sh.split("x"))
        q, s, off = synth(n, k)
        Ls, base = {}, None
        for v in variants:
            Ls[v] = Layer(v, q, s, off, base)
            base = getattr(Ls[v], "base", base)
        for m in ms:
            x = synth_x(m, k)
            xq, gsum, sx = W.quant_rows(x, True)
            y = torch.empty(m, n, dtype=torch.float16, device=DEV)
            tc = (tiles or {}).get(f"{sh}|{m}")
            t = {v: timeit(lambda: Ls[v](x, tuning=None if v == "fp16" else tc)) for v in variants}
            tg = {v: timeit(lambda: Ls[v].gemm(xq, input_scale=sx.view(-1, 1), tuning=tc))
                  for v in variants if v != "fp16"}
            tq = timeit(lambda: W.quant_rows(x, True))
            tcr = timeit(lambda: W.correct_(y, gsum, Ls["v8"].corr))
            print(f"{sh:>12s} {m:5d} " + " ".join(f"{t[v]:9.1f}" for v in variants) +
                  f"  {tg.get('v8', 0):8.1f} {tg.get('v8n', 0):8.1f} {tq:6.1f} {tcr:6.1f}"
                  f"   {t['fp16'] / t['v8']:5.2f} / {t['fp16'] / t['v8n']:5.2f}", flush=True)
            rows.append(dict(shape=sh, m=m, **{f"t_{v}": t[v] for v in variants},
                             **{f"gemm_{v}": tg[v] for v in tg}, quant=tq, corr=tcr,
                             heur={v: Ls[v].heur(m) for v in variants}))
        del Ls
    return rows


def corr_sweep(n=19968, m=8192, g=26):
    print("== correction kernel sweep (us)")
    y = torch.zeros(m, n, dtype=torch.float16, device=DEV)
    gs = torch.randn(g, m, device=DEV)
    c = torch.randn(g, n, device=DEV)
    for bm, bn, w in itertools.product((32, 64, 128), (64, 128, 256), (4, 8)):
        try:
            t = timeit(lambda: W.correct_(y, gs, c, bm, bn, w), budget_ms=100)
        except Exception:  # noqa: BLE001
            continue
        print(f"  BM={bm} BN={bn} warps={w}: {t:8.1f}  ({2 * m * n * 2 / t / 1e3:.0f} GB/s)", flush=True)


TILES = [  # (block_m, block_n, block_k, warp_m, warp_n, stages, ctas)
    (64, 256, 128, 64, 32, 3, 1), (64, 256, 128, 64, 32, 2, 1), (64, 256, 128, 32, 64, 3, 1),
    (128, 256, 128, 64, 32, 2, 1), (128, 128, 128, 64, 32, 3, 1), (128, 128, 128, 32, 64, 3, 1),
    (64, 128, 128, 64, 32, 3, 2), (64, 128, 256, 64, 32, 2, 2), (64, 256, 256, 64, 32, 2, 1),
    (128, 256, 128, 32, 64, 2, 1), (64, 128, 128, 32, 64, 3, 2), (32, 256, 128, 32, 32, 3, 1),
    (64, 64, 128, 64, 32, 3, 2), (128, 128, 256, 64, 32, 2, 1),
]


def tune(shapes, ms, variant="v8"):
    print(f"== tile sweep for {variant} (int8 gemm alone, us); heuristic first")
    out = {}
    for sh in shapes:
        n, k = map(int, sh.split("x"))
        q, s, off = synth(n, k)
        L = Layer(variant, q, s, off)
        for m in ms:
            x = synth_x(m, k)
            xq, gsum, sx = W.quant_rows(x, L.permute)
            isc = sx.view(-1, 1)
            h = L.heur(m)
            ref = L.gemm(xq, isc).float()
            th = timeit(lambda: L.gemm(xq, isc))
            res = [("heur " + str(h["block_shape"]) + str(h["warp_shape"]), th, h)]
            for bm, bn, bk, wm, wn, st, ctas in TILES:
                if n % bn:
                    continue
                for sk in (True, False):
                    cand = dict(h)
                    cand.update(block_shape=(bm, bn, bk), warp_shape=(wm, wn, 128), num_stages=st,
                                num_ctas_per_sm=ctas, use_stream_k=sk)
                    cand["num_sms"] = 82 if sk else min(82, max(1, -(-n // bn) * -(-m // bm) // ctas))
                    try:
                        yy = L.gemm(xq, isc, tuning=cand)
                        torch.cuda.synchronize()
                        if rel(yy, ref) > 1e-4:
                            print(f"    mismatch {bm}x{bn}x{bk} w{wm}x{wn}: {rel(yy, ref):.2e}")
                            continue
                        t = timeit(lambda: L.gemm(xq, isc, tuning=cand), budget_ms=80)
                    except Exception as e:  # noqa: BLE001
                        print(f"    fail {bm}x{bn}x{bk} w{wm}x{wn} s{st} c{ctas}: {str(e).splitlines()[0][:120]}")
                        continue
                    res.append((f"b{bm}x{bn}x{bk} w{wm}x{wn} s{st} c{ctas} sk{int(sk)}", t, cand))
            res.sort(key=lambda r: r[1])
            print(f"  {sh:>12s} M={m:5d} heur {th:9.1f}  best {res[0][1]:9.1f} {res[0][0]} | "
                  f"2nd {res[1][1]:9.1f} {res[1][0]}", flush=True)
            out[f"{sh}|{m}"] = [(r[0], r[1], {kk: r[2][kk] for kk in ("block_shape", "warp_shape", "num_stages",
                                                                       "num_ctas_per_sm", "use_stream_k", "num_sms")})
                                for r in res[:6]]
        del L
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--acc", action="store_true")
    ap.add_argument("--speed", action="store_true")
    ap.add_argument("--tune", action="store_true")
    ap.add_argument("--corr", action="store_true")
    ap.add_argument("--ms", default="640,768,1024,2048,4096,8192")
    ap.add_argument("--shapes", default=TP2)
    ap.add_argument("--tune-ms", default="640,768,2048,8192")
    ap.add_argument("--tune-variant", default="v8")
    ap.add_argument("--real", nargs=2, action="append", default=[], metavar=("FILE", "MODULE"))
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    torch.manual_seed(0)
    print(torch.cuda.get_device_name(), "sm", torch.cuda.get_device_capability(), flush=True)
    res = {}
    if a.check:
        check_variant(a.shapes.split(",")[:2])
    if a.acc:
        cases = [(m.split(".")[-1] + "@" + m.split(".")[-3], *load_real(f, m)) for f, m in a.real]
        if not cases:
            cases.append(("synthetic", *synth(4096, 6656)))
        accuracy(cases)
    if a.corr:
        corr_sweep()
    if a.speed:
        res["speed"] = speed(a.shapes.split(","), [int(x) for x in a.ms.split(",")])
    if a.tune:
        res["tune"] = tune(a.shapes.split(","), [int(x) for x in a.tune_ms.split(",")], a.tune_variant)
    if a.json:
        with open(a.json, "w") as f:
            json.dump(res, f, indent=1, default=str)


if __name__ == "__main__":
    main()
