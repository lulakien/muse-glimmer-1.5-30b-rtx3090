"""qkv_proj + output_gate_proj fusion microbench on real Muse Glimmer weights (humming W4A16, fp16).

usage (inside the vLLM image, one GPU, model at /models/model):
  python3 bench_qkvg.py [--tp 2] [--rank 0] [--layer 5]
Builds the per-rank qkv [q|k|v], gate and fused [q|k|v|gate] humming layers exactly as vLLM does (checkpoint
tensors concatenated along N, then prepare_and_transform_humming_tensors), then for several M:
  * bitwise comparison of each fused variant against the separate GEMMs (fraction of differing outputs, max ulp)
  * time per call from CUDA-graph replay (20 launches per graph)
Fused variants: heuristic (humming's own table for N=4352), "dp" (stream-K off for M <= 8) and "dpall" (stream-K
off for every M). Accuracy of every variant vs an fp64 reference from the dequantized checkpoint weights:
% of outputs equal to the correctly rounded fp16 value ("cr") and relative RMS error.
"""
import argparse
import json
import os
import sys

import torch
from safetensors import safe_open

sys.path.insert(0, os.environ.get("MGFUSE_DIR", "/mgfuse"))

import vllm.utils.humming as _hm  # noqa: E402
from humming.schema import HummingInputSchema, HummingWeightSchema  # noqa: E402

COMPUTE = {"use_batch_invariant": False, "use_f16_accum": False, "gemm_type": "dense"}
K = 6656


def load(model_dir, names):
    idx = json.load(open(os.path.join(model_dir, "model.safetensors.index.json")))["weight_map"]
    out = {}
    for n in names:
        with safe_open(os.path.join(model_dir, idx[n]), "pt") as f:
            out[n] = f.get_tensor(n)
    return out


def build(parts):
    """parts: list of dicts {weight, weight_scale, zero_point} (rows already sharded) -> humming layer."""
    t = {k: torch.cat([p[k] for p in parts], 0).cuda() for k in ("weight", "weight_scale", "zero_point")}
    n = t["weight"].shape[0]
    schema = HummingWeightSchema(b_dtype="uint4", weight_scale_group_size=256, has_zero_point=True,
                                 is_fp_zero_point=True)
    cfg, tensors = _hm.prepare_and_transform_humming_tensors(
        tensors=t, shape_n=n, shape_k=K, weight_schema=schema, input_schema=HummingInputSchema(),
        pad_n_to_multiple=256, pad_k_to_multiple=128, has_bias=False, torch_dtype=torch.float16, device="cuda")
    return {"cfg": cfg, "t": tensors, "n": n, "locks": _hm.create_humming_locks("cuda")}


def gemm(L, x, tuning=None):
    return _hm.humming_forward(L["cfg"], inputs=x, weight=L["t"]["weight"], weight_scale=L["t"]["weight_scale"],
                               zero_point=L["t"]["zero_point"], locks=L["locks"], compute_config=COMPUTE,
                               tuning_config=tuning)


def time_graph(fn, reps=20, iters=10):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    s = torch.cuda.Stream()
    with torch.cuda.stream(s):
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=s):
            for _ in range(reps):
                fn()
    torch.cuda.synchronize()
    for _ in range(3):
        g.replay()
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
    e0.record()
    for _ in range(iters):
        g.replay()
    e1.record()
    torch.cuda.synchronize()
    return e0.elapsed_time(e1) / (reps * iters) * 1000


def diff(a, b):
    ne = (a != b)
    if not ne.any():
        return "identical"
    u = (a.view(torch.int16).int() - b.view(torch.int16).int()).abs()
    return f"{ne.float().mean().item() * 100:.3f}% differ, max {u.max().item()} ulp"


def dequant(parts):
    """fp64 reference weights [N, K] from the checkpoint tensors: w = (q - zp) * s, low nibble = even column."""
    w = torch.cat([p["weight"] for p in parts], 0).cuda().contiguous().view(torch.uint8)
    q = torch.stack([w & 0x0F, w >> 4], -1).reshape(w.shape[0], -1).double()
    s = torch.cat([p["weight_scale"] for p in parts], 0).cuda().double().repeat_interleave(256, 1)
    z = torch.cat([p["zero_point"] for p in parts], 0).cuda().double().repeat_interleave(256, 1)
    return (q - z) * s


def err(out, ref):
    """vs the fp64 reference: % outputs equal to the correctly rounded fp16 value, relative RMS error."""
    cr = (out == ref.half()).float().mean().item() * 100
    rel = ((out.double() - ref).pow(2).mean().sqrt() / ref.pow(2).mean().sqrt()).item()
    return f"{cr:5.1f}% cr, rel-rms {rel:.2e}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tp", type=int, default=2)
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--layer", type=int, default=5)
    ap.add_argument("--model", default="/models/model")
    ap.add_argument("--ms", default="1,8,11,16,24,32,48,64,96,128,256,683,2048")
    args = ap.parse_args()
    import mgfuse_ops as MG  # noqa: E402

    p = f"model.language_model.layers.{args.layer}.self_attn."
    names = [p + f"{m}.{t}" for m in ("q_proj", "k_proj", "v_proj", "gate_proj")
             for t in ("weight", "weight_scale", "zero_point")]
    W = load(args.model, names)
    tp, r = args.tp, args.rank

    def shard(m):
        d = {t: W[p + f"{m}.{t}"] for t in ("weight", "weight_scale", "zero_point")}
        rows = d["weight"].shape[0] // tp
        return {t: v[r * rows:(r + 1) * rows] for t, v in d.items()}

    q, k, v, g = (shard(m) for m in ("q_proj", "k_proj", "v_proj", "gate_proj"))
    Lqkv, Lg, Lf = build([q, k, v]), build([g]), build([q, k, v, g])
    nq = Lqkv["n"]
    print(f"TP{tp} rank {r} layer {args.layer}: qkv N={nq}, gate N={Lg['n']}, fused N={Lf['n']}")
    tabs = {"heur": None, "dp": MG.qkvg_tuning_json(Lf["n"], K, "dp"), "dpall": MG.qkvg_tuning_json(Lf["n"], K, "dpall")}
    MG.qkvg_tuning_table(Lf["n"], K, "dp", verbose=True)
    Wref = dequant([q, k, v, g])
    torch.manual_seed(0)
    for m in [int(x) for x in args.ms.split(",")]:
        x = (torch.randn(m, K, device="cuda") * 1.0).half()
        ref = x.double() @ Wref.T
        sep = torch.cat([gemm(Lqkv, x), gemm(Lg, x)], 1)
        line = [f"M={m:5d} separate {time_graph(lambda: (gemm(Lqkv, x), gemm(Lg, x))):7.2f} us"]
        acc = [f"   separate: {err(sep, ref)}"]
        for nm, tun in tabs.items():
            out = gemm(Lf, x, tun)
            line.append(f"{nm} {time_graph(lambda: gemm(Lf, x, tun)):7.2f}")
            acc.append(f"{nm}: {err(out, ref)} ({diff(out, sep)} vs separate)")
        print(" | ".join(line))
        print("   " + " | ".join(acc), flush=True)


if __name__ == "__main__":
    main()
