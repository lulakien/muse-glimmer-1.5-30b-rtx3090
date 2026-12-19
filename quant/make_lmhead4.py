#!/usr/bin/env python3
"""Variant of a convert_humming.py checkpoint with Meta's packed INT4 lm_head (exact trained codes) instead of the
BF16 dequant. Unchanged shards are hard-linked. Needs the lmhead4 overlay. usage: make_lmhead4.py SRC_INT4 BASE OUT [--embed]
--embed also keeps the INT4 embedding table (needs the embed4 overlay + lmhead4's Int4EmbeddingMethod)."""
import json, os, shutil, sys
from safetensors import safe_open
from safetensors.torch import save_file
src, base, out = sys.argv[1:4]
EMBED = "--embed" in sys.argv[4:]
E = "model.language_model.embed_tokens"
os.makedirs(out, exist_ok=True)
wm = json.load(open(f"{base}/model.safetensors.index.json"))["weight_map"]
sm = json.load(open(f"{src}/model.safetensors.index.json"))["weight_map"]
f = wm["lm_head.weight"]
tensors = {}
with safe_open(f"{base}/{f}", "pt") as h:
    for k in h.keys():
        if k != "lm_head.weight" and not (EMBED and k == E + ".weight"):
            tensors[k] = h.get_tensor(k)
g = lambda n: safe_open(f"{src}/{sm[n]}", "pt").get_tensor(n)
tensors["lm_head.weight"] = g("lm_head.weight_packed").view(__import__("torch").int32)
tensors["lm_head.weight_scale"] = g("lm_head.weight_scale")
tensors["lm_head.zero_point"] = -g("lm_head.weight_offset")
if EMBED:
    assert wm[E + ".weight"] == f, "embed and lm_head expected in the same shard"
    tensors[E + ".weight"] = g(E + ".weight_packed").view(__import__("torch").int32)
    tensors[E + ".weight_scale"] = g(E + ".weight_scale")
    tensors[E + ".zero_point"] = -g(E + ".weight_offset")
nf = "model-lmhead4.safetensors"
save_file(tensors, f"{out}/{nf}", metadata={"format": "pt"})
wm = {k: v for k, v in wm.items() if v != f}
wm.update({k: nf for k in tensors})
for fn in os.listdir(base):
    if fn == f or fn in ("model.safetensors.index.json", "config.json"): continue
    if fn.endswith(".safetensors"): os.link(f"{base}/{fn}", f"{out}/{fn}")
    else: shutil.copy2(f"{base}/{fn}", f"{out}/{fn}")
json.dump({"metadata": {}, "weight_map": wm}, open(f"{out}/model.safetensors.index.json", "w"), indent=1)
cfg = json.load(open(f"{base}/config.json"))
q = cfg["quantization_config"]; q["lm_head_quantized"] = True
if EMBED: q["embed_quantized"] = True
q["modules_to_not_convert"] = [m for m in q["modules_to_not_convert"] if m != "lm_head"]
json.dump(cfg, open(f"{out}/config.json", "w"), indent=2)
print("ok", out)
