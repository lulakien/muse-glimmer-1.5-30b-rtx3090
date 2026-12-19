"""Print humming's heuristic tuning tables (per shape_m interval) for the attention-input GEMMs of Muse Glimmer
(qkv, output gate, fused qkv+gate; TP2 and TP1 shards) and the stream-K slice partition at decode M.
Run inside the vLLM image with one GPU visible (needs the device properties)."""
import json, math
import torch
from humming.config import LayerConfig
from humming.tune import get_heuristics_config

BASE = json.loads('{"sm_version": 86, "shape_n": 2304, "shape_k": 6656, "pad_shape_n": 0, "pad_shape_k": 0, "num_experts": 0, "b_dtype": "uint4", "a_dtype": "float16", "c_dtype": "float16", "bs_dtype": "float16", "as_dtype": null, "input_quant_mode": "none", "input_scale_group_size": 0, "weight_scale_group_size": 256, "weight_scale_group_size_n": 0, "weight_scale_type": "group", "weight_scale_2_type": "none", "use_int_weight_scale": false, "use_fused_e8m0_scale": false, "has_zero_point": true, "is_fp_zero_point": true, "has_bias": false, "use_packed_k_layout": false}')
COMPUTE = {"use_batch_invariant": False, "use_f16_accum": False, "gemm_type": "dense"}

def table(n):
    lc = LayerConfig(**dict(BASE, shape_n=n))
    return get_heuristics_config(lc, **COMPUTE, device=0)

def short(c):
    keep = ("block_shape", "warp_shape", "use_stream_k", "num_sms", "num_stages", "num_ctas_per_sm", "raster_group_m", "output_chunk_rows", "mma_type", "use_pdl")
    return {k: c.get(k) for k in keep if k in c} | {k: v for k, v in c.items() if k not in keep}

for tp, shapes in (("TP2", (2304, 2048, 4352)), ("TP1", (4608, 4096, 8704))):
    print(f"===== {tp}")
    tabs = {n: table(n) for n in shapes}
    for n in shapes:
        print(f"--- N={n}: {len(tabs[n])} intervals")
        for lo, hi, c in tabs[n]:
            print(f"  m in ({lo},{hi}]: {json.dumps(short(c))}")
    # compare qkv/gate/fused per interval boundaries
    bounds = sorted({b for n in shapes for lo, hi, _ in tabs[n] for b in (lo, hi)})
    def cfg_at(n, m):
        for lo, hi, c in tabs[n]:
            if lo < m <= hi:
                return c
    print("--- per-m comparison (config minus num_sms equal?)")
    for m in [1, 2, 4, 8, 16, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048, 3072, 4096, 8192]:
        cs = [dict(cfg_at(n, m)) for n in shapes]
        sms = [c.pop("num_sms", None) for c in cs]
        print(f"  m={m:5d} qkv==gate:{cs[0]==cs[1]}  qkv==fused:{cs[0]==cs[2]}  num_sms={sms}  "
              f"blocks={[c['block_shape'] for c in cs]} streamk={[c['use_stream_k'] for c in cs]} stages={[c['num_stages'] for c in cs]}")
