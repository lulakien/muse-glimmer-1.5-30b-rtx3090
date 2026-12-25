#!/usr/bin/env python3
"""Tile search for the decode GEMMs on ONE idle GPU inside the vLLM image (run_sweep.sh; never beside a server).

Synthetic uint4 / gs256 / fp16 scale + fp zero point weights. Time: CUDA-graph replays, candidates interleaved over
several rounds, >= 24 MB of weights in rotation so L2 never holds them. Error: relative RMS against the fp32 GEMM.
For every bucket of rows (humming's own limits: 8, 16, 32, 48) all tiles that fit are timed at the largest row count, then
the eight fastest and humming's own at the row counts the draft lengths produce.
  sweep.py --shapes 19968x6656,... --out DIR/x.json     search (~3 min per shape), writes every finalist
  sweep.py --pick muse_tiles.json x.json y.json ...     the winners in the overlay's table format
  sweep.py --verify muse_tiles.json                     through the overlay's code path: right tile, speed, error
A winner is faster than humming's tile at every row count, by 2% on average, with at most 5% more rounding error (of
~4e-4 relative; most winners have less, because one tile adds up its whole K in fp32)."""
import argparse
import itertools
import json
import os
import statistics as S
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import muse_tiles

SMS, SMEM = 82, 99 * 1024
# bucket: row counts to time. Decode: n streams x (K + 1), K + 1 in 4, 8, 12, 16. 4096: the fp16 GEMMs of prefill parts
ROWS = {8: (4, 8), 16: (12, 16), 32: (20, 24, 32), 48: (36, 40, 48), 64: (56, 60, 64), 96: (72, 84, 96),
        4096: (640, 1280, 1408, 2048)}
CC = json.dumps({"use_batch_invariant": False, "use_f16_accum": False, "gemm_type": "dense"})
DEV = "cuda"
ERR_TOL = 1.05


def cfg(b, w, stream_k, stages, ctas=1, sms=SMS):
    return dict(block_shape=b, warp_shape=w, use_stream_k=stream_k, use_f16_accum=False, num_sms=sms, num_stages=stages,
                num_ctas_per_sm=ctas, output_chunk_rows=0, use_pdl=False, mma_type="mma", raster_group_m=1)


def misfit(lc, c):
    """Why the config cannot run (at num_ctas_per_sm tiles per SM), or None. Uses humming's own estimators."""
    from humming.config import GemmType, TuningConfig
    from humming.config.mma import get_register_budget_error
    from humming.utils.smem import estimate_smem_size_layer
    t = TuningConfig(**{a: b for a, b in c.items() if a not in ("num_sms", "use_f16_accum")})
    s = estimate_smem_size_layer(lc, c["block_shape"], GemmType.DENSE, c["num_stages"], warp_shape=c["warp_shape"])
    if t.num_threads > 1024:
        return f"{t.num_threads} threads"
    if s * c["num_ctas_per_sm"] > SMEM:
        return f"smem {s} x {c['num_ctas_per_sm']}"
    return get_register_budget_error(lc, t, False, 65536)


def grid(n, k, bm):
    """Tiles worth compiling: one block covers the bucket's rows (prefill: 64-256 rows); 4 to 16 warps; enough stages to
    hide a DRAM read; data-parallel tiles fill at most one wave (prefill and lm_head: any number)."""
    out, small, big = {}, bm <= 16, bm > 96
    mn = ((64, 256), (128, 128), (128, 256), (256, 64), (256, 128), (256, 256)) if big else [(bm, x) for x in (64, 128, 256, 512)]
    for (m, bn), bk, wn, wk, st, sk in itertools.product(mn, (32, 64, 128) if big else (64, 128, 256), (32, 64), (32, 64),
                                                         (3, 4) if small else (2, 3), (0, 1)):
        if n % bn or k % bk or bk % wk or (small and (wn, wk) not in ((64, 32), (32, 64))) or (bn == 512 and bk > 64):
            continue
        for wm in ((m,) if m <= 48 else (m // 2,) if m == 96 else (64, 32) if m == 64 else (64,)):
            warps, tiles = (m // wm) * (bn // wn) * (bk // wk), n // bn
            if not (2 if small and bn == 64 else 4) <= warps <= 16:
                continue
            for ct in (1, 2):
                waves = big or n > 40000
                if sk and not waves and (tiles > SMS * 4 or (ct == 2 and bn * bk > 64 * 128)):
                    continue
                if not sk and not waves and (tiles > SMS * ct or (ct == 2 and tiles <= SMS // 2)):
                    continue
                c = cfg((m, bn, bk), (wm, wn, wk), bool(sk), st, ct, SMS if sk or waves else -(-tiles // ct))
                name = f"{'sk' if sk else 'dp'}{ct}_" + (f"{m}x" if m != bm else "") + f"{bn}x{bk}_w" + (f"{wm}x" if wm != bm else "")
                out[f"{name}{wn}x{wk}_st{st}"] = c
    return out


def layer(H, n, k, seed):
    from humming.schema import HummingInputSchema, HummingWeightSchema
    g = torch.Generator(DEV).manual_seed(seed)
    w = torch.randint(-2**31, 2**31 - 1, (n, k // 8), dtype=torch.int32, device=DEV, generator=g)
    s = (torch.rand(n, k // 256, device=DEV, generator=g) * 2e-3 + 1e-3).half()
    z = (7 + torch.rand(n, k // 256, device=DEV, generator=g)).half()
    ref = None
    if seed == 0:  # low nibble = even column
        b = w.view(torch.uint8)
        q = torch.stack([b & 15, b >> 4], -1).view(n, k // 256, 256).float()
        ref = ((q - z.float()[..., None]) * s.float()[..., None]).view(n, k)
        del q, b
    lc, t = H.prepare_and_transform_humming_tensors(
        tensors={"weight": w, "weight_scale": s, "zero_point": z}, shape_n=n, shape_k=k,
        weight_schema=HummingWeightSchema(b_dtype="uint4", weight_scale_group_size=256, has_zero_point=True,
                                          is_fp_zero_point=True),
        input_schema=HummingInputSchema(), pad_n_to_multiple=256, pad_k_to_multiple=128, has_bias=False,
        torch_dtype=torch.float16, device=DEV)
    return lc, t, ref


class Bench:
    def __init__(self, n, k):
        import vllm.utils.humming as H
        self.H, self.n, self.k = H, n, k
        copies = min(4, int(24e6 // (n * k * .515625)) + 1)
        ls = [layer(H, n, k, i) for i in range(copies)]
        self.lc, self.ts, self.ref = ls[0][0], [x[1] for x in ls], ls[0][2]
        self.locks = H.create_humming_locks(DEV)
        self.stock = H.get_heuristics_config(self.lc, device=0)  # passed explicitly: compiles one kernel, not the list

    def humming_tile(self, m):
        return next(c for lo, hi, c in self.stock if lo < m <= hi)

    def run(self, t, x, tun):
        return self.H.humming_forward(self.lc, inputs=x, weight=t["weight"], weight_scale=t["weight_scale"],
                                      zero_point=t["zero_point"], locks=self.locks, compute_config=CC, tuning_config=tun)

    def graph(self, x, tun, reps=24):
        for t in self.ts:
            self.run(t, x, tun)
        g, st = torch.cuda.CUDAGraph(), torch.cuda.Stream()
        with torch.cuda.graph(g, stream=st):
            for i in range(reps):
                self.run(self.ts[i % len(self.ts)], x, tun)
        return g, reps

    @staticmethod
    def time(g, reps, it=10):
        g.replay()
        torch.cuda.synchronize()
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        for _ in range(it):
            g.replay()
        b.record()
        torch.cuda.synchronize()
        return a.elapsed_time(b) / reps / it * 1e3

    def compare(self, m, tuns, rounds=5):
        """{name: (us, rel err)}; the median of interleaved rounds."""
        gen = torch.Generator(DEV).manual_seed(m)
        x = torch.randn(m, self.k, device=DEV, generator=gen).half()
        ref = x.float() @ self.ref.T
        graphs, err = {}, {}
        for name, tun in tuns.items():
            try:
                y = self.run(self.ts[0], x, tun)
                err[name] = ((y.float() - ref).norm() / ref.norm()).item()
                graphs[name] = self.graph(x, tun)
            except Exception as e:  # a candidate humming rejects (not the baseline)
                if name == "humming":
                    raise
                print(f"  skip {name}: {str(e)[:160]}", flush=True)
        for _ in range(3):  # not recorded: clocks drop while candidates compile on the CPU
            for g, reps in graphs.values():
                self.time(g, reps)
        t = {name: [] for name in graphs}
        for _ in range(rounds):
            for name, (g, reps) in graphs.items():
                t[name].append(self.time(g, reps))
        return {name: (S.median(v), err[name]) for name, v in t.items()}


def search(shapes, buckets, out):
    res = {}
    for shape in shapes:
        n, k = map(int, shape.split("x"))
        B = Bench(n, k)
        for bm in buckets:
            c = {x: y for x, y in grid(n, k, bm).items() if not misfit(B.lc, y)}
            first, names = {}, list(c)
            for i in range(0, len(names), 24 if bm <= 96 else 12):  # small groups: every graph holds references
                r = B.compare(max(ROWS[bm]), {"humming": B.humming_tile(max(ROWS[bm])), **{x: c[x] for x in names[i:i + 24]}}, rounds=2)
                h = r.pop("humming")
                first.update({x: v[0] / h[0] for x, v in r.items() if v[1] <= ERR_TOL * h[1]})
                torch.cuda.empty_cache()
            top = sorted(first, key=first.get)[:8]
            hc = B.humming_tile(max(ROWS[bm]))
            print(f"== {shape} bucket {bm}: {len(c)} tiles fit; humming {hc['block_shape']} {hc['warp_shape']} "
                  f"stream_k={hc['use_stream_k']} stages={hc['num_stages']} ctas={hc.get('num_ctas_per_sm')}", flush=True)
            rows, last = {}, max(ROWS[bm])
            lo, hi = next((lo, hi) for lo, hi, _ in B.stock if lo < last <= hi)  # humming's own range: the count must stay
            for m in (m for m in ROWS[bm] if m > lo):
                r = rows[m] = B.compare(m, {"humming": B.humming_tile(m), **{x: c[x] for x in top}})
                h = r["humming"]
                print(f"  rows {m}: humming {h[0]:.2f} us err {h[1]:.3e} | " + "  ".join(
                    f"{x} {100 * (v[0] / h[0] - 1):+.1f}% e{v[1] / h[1]:.3f}"
                    for x, v in sorted(r.items(), key=lambda q: q[1][0]) if x != "humming"), flush=True)
            res[f"{shape}:{bm}"] = {"range": [lo, hi], "rows": rows, "cfg": {x: c[x] for x in top}}
            with open(out, "w") as f:
                json.dump(res, f, indent=1)
        del B
        torch.cuda.empty_cache()


def pick(out, files):
    """Buckets that are not listed keep humming's tile (a later file replaces the same shape and bucket)."""
    table = {}
    for f in files:
        for key, r in json.load(open(f)).items():
            shape = key.split(":")[0]
            best = None
            for name in r["cfg"]:
                rows = list(r["rows"].values())
                if any(name not in v or v[name][1] > ERR_TOL * v["humming"][1] for v in rows):
                    continue
                g = [v["humming"][0] - v[name][0] for v in rows]
                rel = [a / v["humming"][0] for a, v in zip(g, rows)]
                if min(g) > 0 and S.mean(rel) >= .02 and (best is None or S.mean(g) > best[1]):
                    best = (name, S.mean(g), rel)
            h = {m: round(v["humming"][0], 1) for m, v in r["rows"].items()}
            print(f"{shape:12s} rows {tuple(r['range'])}: humming {h} us ->", "keep humming's" if best is None else
                  f"{best[0]} ({', '.join(f'{-100 * x:.1f}%' for x in best[2])}), {best[1] * 52 / 1e3:.2f} ms per step")
            if best:
                table.setdefault(shape, []).append([*r["range"], r["cfg"][best[0]]])
    with open(out, "w") as f:
        json.dump({k: sorted(v, key=lambda x: x[0]) for k, v in table.items()}, f, indent=1)
    muse_tiles.load(out)


def verify(path):
    """Through the overlay's code path (tuning_config=None): right kernel per row count, speed, error."""
    import humming.tune.sm8x as sm8x
    from humming.kernel.humming import HummingKernel
    import humming.tune as T
    table = muse_tiles.load(path)
    if not table:
        sys.exit("empty table, nothing to verify")
    bad = 0
    for (n, k), rows in table.items():
        B = Bench(n, k)
        old = sm8x.Sm86Heuristics.__dict__.get("get_configs")  # None: inherited
        muse_tiles.install(sm8x, table)
        T._get_heuristics_config.cache_clear()
        HummingKernel._str2kernel_cache.clear()
        for lo, hi, c in rows:
            for m in (lo + 1, hi):
                r = B.compare(m, {"humming": B.humming_tile(m), "overlay": None})
                kern = HummingKernel.prepare_kernels(B.lc.to_str(), CC, None, 0).view(-1, 4).tolist()
                kern = HummingKernel._id2kernel[next(q[2] for q in kern if q[0] < m <= q[1])]
                same = (tuple(kern.block_shape), tuple(kern.warp_shape)) == (c["block_shape"], c["warp_shape"])
                ok = same and r["overlay"][1] <= ERR_TOL * r["humming"][1] and r["overlay"][0] < r["humming"][0]
                bad += not ok
                print(f"{'ok ' if ok else 'BAD'} {n}x{k} rows {m}: {r['humming'][0]:.2f} -> {r['overlay'][0]:.2f} us, "
                      f"err {r['humming'][1]:.3e} -> {r['overlay'][1]:.3e}, tile {tuple(kern.block_shape)}", flush=True)
        if old is None:
            del sm8x.Sm86Heuristics.get_configs
        else:
            sm8x.Sm86Heuristics.get_configs = old
        T._get_heuristics_config.cache_clear()
        HummingKernel._str2kernel_cache.clear()
        del B
        torch.cuda.empty_cache()
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shapes", help="per-GPU N x K, e.g. 19968x6656,6656x2048")
    ap.add_argument("--buckets", default="8,16,32,48")
    ap.add_argument("--out", default="/out/sweep.json")
    ap.add_argument("--pick", nargs="+", metavar="FILE", help="OUT.json SWEEP.json ...")
    ap.add_argument("--verify", metavar="TABLE")
    a = ap.parse_args()
    if a.pick:
        pick(a.pick[0], a.pick[1:])
    else:
        with torch.inference_mode():
            verify(a.verify) if a.verify else search(a.shapes.split(","), [int(b) for b in a.buckets.split(",")], a.out)
