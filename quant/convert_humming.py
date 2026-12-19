#!/usr/bin/env python3
"""Meta's Muse-Glimmer-1.5-30B-INT4 (QAD-trained fractional_q4) -> a vLLM `humming` W4A16 checkpoint.

Lossless for every quantized linear: the trained 4-bit codes, fp16 group-256 scales and fp16 fractional
offsets are kept bit for bit.
  * `<m>.weight_packed`  uint8 [N, K/2] (low nibble = even column)  -> `<m>.weight` int32 [N, K/8] (same bytes;
    humming's nibble order matches, see tests/nibble_order.py)
  * `<m>.weight_scale`   fp16 [N, K/256]                             -> `<m>.weight_scale` (unchanged)
  * `<m>.weight_offset`  fp16 [N, K/256]  dequant (q + off) * s      -> `<m>.zero_point` = -off (humming: (q - zp) * s)
embed_tokens and lm_head are dequantized to BF16 with Meta's formula (vLLM's embedding has no quantized path and
the humming config always skips lm_head); this is exact w.r.t. the trained BF16 values.
Vision: `--vision none` drops it (serve with --language-model-only); `--vision int4src` dequantizes Meta's PTQ vision
encoder to BF16 (q4_1/q8_0 formulas) and keeps the INT4 repo's BF16 adapter/projection (trained with the INT4 LM).

usage: convert_humming.py --src <int4 repo dir> --out <dir> [--vision none|int4src] [--shard-gb 4]
drafter: convert_humming.py --src <INT4-assistant dir> --out <dir> --extra-skip kernel_projection,hidden_projection
"""
import argparse, json, os, shutil, sys
import torch
from safetensors import safe_open
from safetensors.torch import save_file

LM_SUFFIXES = (".weight_packed", ".weight_scale", ".weight_offset")


def unpack_u4(pk):
    n, k2 = pk.shape
    return torch.stack([pk & 0x0F, pk >> 4], -1).reshape(n, k2 * 2)


def dequant_lm(pk, s, off):  # Meta's packed_quant_config.json formula
    q = unpack_u4(pk).float()
    n, k = q.shape
    return ((q.view(n, k // 256, 256) + off.float()[..., None]) * s.float()[..., None]).view(n, k).to(torch.bfloat16)


def dequant_vis_int4(pk, s, mn):
    q = unpack_u4(pk).float()
    n, k = q.shape
    return (q.view(n, k // 32, 32) * s.float()[..., None] + mn.float()[..., None]).view(n, k).to(torch.bfloat16)


def dequant_vis_int8(w, s):
    n, k = w.shape
    return (w.float().view(n, k // 32, 32) * s.float()[..., None]).view(n, k).to(torch.bfloat16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--vision", default="none", choices=["none", "int4src"])
    ap.add_argument("--shard-gb", type=float, default=4.0)
    ap.add_argument("--extra-skip", default="", help="comma list of extra modules_to_not_convert substrings")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    wmap = json.load(open(os.path.join(a.src, "model.safetensors.index.json")))["weight_map"]
    files = sorted(set(wmap.values()))
    handles = {f: safe_open(os.path.join(a.src, f), "pt") for f in files}
    get = lambda name: handles[wmap[name]].get_tensor(name)

    names = sorted(wmap)
    modules = sorted({n[: -len(".weight_packed")] for n in names if n.endswith(".weight_packed")})
    lm_mods = [m for m in modules if "vision" not in m]
    out, size, idx, index = {}, 0, 0, {}
    limit = int(a.shard_gb * 1e9)

    def flush(final=False):
        nonlocal out, size, idx
        if not out:
            return
        idx += 1
        fn = f"model-{idx:05d}.safetensors"
        save_file(out, os.path.join(a.out, fn), metadata={"format": "pt"})
        for k in out:
            index[k] = fn
        print(f"wrote {fn} ({size / 1e9:.2f} GB, {len(out)} tensors)", flush=True)
        out, size = {}, 0

    def put(k, t):
        nonlocal size
        out[k] = t.contiguous()
        size += t.numel() * t.element_size()
        if size >= limit:
            flush()

    done = set()
    for m in lm_mods:
        pk, s, off = get(m + ".weight_packed"), get(m + ".weight_scale"), get(m + ".weight_offset")
        assert pk.dtype == torch.uint8 and s.dtype == torch.float16 and off.dtype == torch.float16, m
        assert s.shape[1] * 128 == pk.shape[1], (m, pk.shape, s.shape)
        if m.endswith("embed_tokens") or m == "lm_head":
            put(m + ".weight", dequant_lm(pk, s, off))
        else:
            put(m + ".weight", pk.view(torch.int32))
            put(m + ".weight_scale", s)
            put(m + ".zero_point", -off)  # exact (sign flip)
        done.update(m + sfx for sfx in LM_SUFFIXES)

    vis_mods = [m for m in modules if "vision" in m]
    for n in names:
        if n in done:
            continue
        if "vision" in n:
            continue
        put(n, get(n))  # LM norms (bf16)
    if a.vision == "int4src":
        for m in vis_mods:
            put(m + ".weight", dequant_vis_int4(get(m + ".weight_packed"), get(m + ".weight_scale"), get(m + ".weight_min")))
            done.update(m + sfx for sfx in (".weight_packed", ".weight_scale", ".weight_min"))
        for n in names:
            if n in done or "vision" not in n:
                continue
            if n.endswith(".weight_scale"):
                continue  # int8 scales, consumed below
            t = get(n)
            if t.dtype == torch.int8:
                t = dequant_vis_int8(t, get(n[: -len(".weight")] + ".weight_scale"))
            put(n, t)
    flush(final=True)

    json.dump({"metadata": {}, "weight_map": index}, open(os.path.join(a.out, "model.safetensors.index.json"), "w"), indent=1)
    cfg = json.load(open(os.path.join(a.src, "config.json")))
    cfg["quantization_config"] = {
        "quant_method": "humming", "dtype": "uint4", "group_size": 256,
        "has_zero_point": True, "is_fp_zero_point": True,
        "modules_to_not_convert": ["vision_encoder", "vision_adapter", "vision_projection", "lm_head"]
        + [x for x in a.extra_skip.split(",") if x],
        "source": "Meta fractional_q4 (gs256) from " + os.path.basename(os.path.abspath(a.src)) + "; codes/scales/offsets unchanged",
    }
    json.dump(cfg, open(os.path.join(a.out, "config.json"), "w"), indent=2)
    for f in os.listdir(a.src):
        if f.endswith(".safetensors") or f in ("config.json", "model.safetensors.index.json") or f.startswith("."):
            continue
        shutil.copy2(os.path.join(a.src, f), os.path.join(a.out, f))
    json.dump({"src": os.path.abspath(a.src), "vision": a.vision, "tool": "quant/convert_humming.py"},
              open(os.path.join(a.out, "CONVERSION.json"), "w"), indent=1)
    print("done", len(index), "tensors")


if __name__ == "__main__":
    sys.exit(main())
