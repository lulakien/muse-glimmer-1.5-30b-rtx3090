import json, sys, torch
from safetensors import safe_open
src, out = sys.argv[1], sys.argv[2]
ws = json.load(open(f"{src}/model.safetensors.index.json"))["weight_map"]
wo = json.load(open(f"{out}/model.safetensors.index.json"))["weight_map"]
g = lambda d, m, n: safe_open(f"{d}/{m[n]}", "pt").get_tensor(n)
bad = 0
for m in [k[:-14] for k in ws if k.endswith(".weight_packed")][::7]:
    if "vision" in m: continue
    if m.endswith("embed_tokens") or m == "lm_head": continue
    pk, s, off = g(src, ws, m + ".weight_packed"), g(src, ws, m + ".weight_scale"), g(src, ws, m + ".weight_offset")
    w, s2, z = g(out, wo, m + ".weight"), g(out, wo, m + ".weight_scale"), g(out, wo, m + ".zero_point")
    ok = torch.equal(w.view(torch.uint8), pk) and torch.equal(s2, s) and torch.equal(z, -off)
    bad += not ok
off = torch.cat([g(src, ws, k).flatten().float() for k in ws if k.endswith(".weight_offset") and "vision" not in k])
print("checked, mismatches:", bad, "| offset range", off.min().item(), off.max().item(),
      "| frac of groups with -off in [0,15]:", ((-off >= 0) & (-off <= 15)).float().mean().item())
