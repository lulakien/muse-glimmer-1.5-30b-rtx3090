#!/usr/bin/env python3
"""Map humming's repacked uint4 weight layouts (fp16-activation vs int8-activation kernels) to (n, k).

Runs on one GPU inside the vLLM image. Prints, for the first words of the first lanes, which (n, k) each nibble
holds, and checks whether the int8 kernel's per-thread k sets are a fixed permutation of the fp16 ones.
"""
import torch
from humming import dtypes
from humming.schema import HummingInputSchema, HummingWeightSchema
from humming.transform import prepare_and_transform_humming_tensors

N, K, GS = 128, 512, 256
dev = "cuda"


def pack(q):  # [N, K] uint8 0..15 -> [N, K/8] int32, low nibble = even column (Meta / humming order)
    pk = (q[:, 0::2] | (q[:, 1::2] << 4)).contiguous()
    return pk.view(torch.int32)


def nibbles(words):  # int32 tensor -> flat uint8 nibble array (low nibble first)
    b = words.contiguous().view(torch.uint8).flatten()
    return torch.stack([b & 0xF, b >> 4], -1).flatten()


def transformed(q, a_int8, zp_mode):
    ws = HummingWeightSchema(b_dtype=dtypes.uint4, bs_dtype=dtypes.float16, weight_scale_group_size=GS,
                             has_zero_point=zp_mode != "none", is_fp_zero_point=zp_mode == "fp")
    ins = HummingInputSchema(a_dtype=dtypes.int8) if a_int8 else HummingInputSchema(a_dtype=dtypes.float16)
    t = {"weight": pack(q), "weight_scale": torch.ones(N, K // GS, dtype=torch.float16, device=dev)}
    if zp_mode == "fp":
        t["zero_point"] = torch.zeros(N, K // GS, dtype=torch.float16, device=dev)
    elif zp_mode == "int":
        t["zero_point"] = torch.zeros(N // 8, K // GS, dtype=torch.int32, device=dev)
    cfg, out = prepare_and_transform_humming_tensors(t, N, K, ws, ins, torch_dtype=torch.float16, device=dev)
    return cfg, out["weight"]


def coords(a_int8, zp_mode):
    n = torch.arange(N, device=dev)[:, None].expand(N, K)
    k = torch.arange(K, device=dev)[None, :].expand(N, K)
    code = n * K + k  # 16 bits
    vals = []
    for j in range(4):
        q = ((code >> (4 * j)) & 0xF).to(torch.uint8)
        cfg, w = transformed(q, a_int8, zp_mode)
        vals.append(nibbles(w).long())
    c = vals[0] | (vals[1] << 4) | (vals[2] << 8) | (vals[3] << 12)
    flat_xor = getattr(cfg, "use_flat_weight", False) and a_int8
    if flat_xor:  # flat int8 layout stores signed codes q ^ 8
        c = sum(((vals[j] ^ 8) << (4 * j)) for j in range(4))
    return cfg, w.shape, c // K, c % K


for name, a8, zp in (("fp16 act, fp zp", False, "fp"), ("int8 act, int zp", True, "int"),
                     ("int8 act, no zp (ldmatrix/flat)", True, "none")):
    cfg, shape, cn, ck = coords(a8, zp)
    print(f"== {name}: weight {tuple(shape)} flat={cfg.use_flat_weight} ldmatrix={cfg.use_ldmatrix_dequant}")
    # bijection check
    lin = (cn * K + ck)
    assert torch.unique(lin).numel() == N * K, "not a permutation"
    for idx in range(0, 6):  # first int4 vectors (32 nibbles each)
        s = idx * 32
        print(f"  int4 vec {idx}: " + " ".join(f"({int(cn[s+i])},{int(ck[s+i])})" for i in range(32)))
