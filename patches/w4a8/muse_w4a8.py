"""W4A8 prefill for Muse Glimmer's fractional_q4 weights on humming (patches/w4a8).

Meta trained the INT4 checkpoint for INT8 activations: dynamic per-token symmetric, fp16 scale, rtne, clamp +-127
(qat_quantization_spec.json). Weights: w = (q + off) * s (uint4 q, gs 256, fp16 s and off). Humming's int8 kernel
takes integer zero points only, so with zi = round(-off) (all offsets lie in [-14.7, -0.45]) and
frac = off + zi (exact in fp16, |frac| <= 0.5):

    y = sx * [ sum_g s_g * sum_{k in g} qx_k (q_k - zi_g)  +  sum_g (sum_{k in g} qx_k) * frac_g * s_g ]

The first term runs in the int8 kernel (int32 per group, fp32 across groups, exact fp16 scales); the second is a
rank-G correction (fused Triton kernel, fp32). No extra weight copy: the int8 kernel reads the fp16 kernel's
weight tensor (humming 16-bit-activation layout) through patched loaders (LayerConfig.use_f16_weight_layout),
which only requires the activation columns to be permuted within every 32-wide K block -- done for free by the
quantizer below. Scales and the fp zero point of the fp16 kernel are shared as well (the correction reads them in
their transformed layout); the only new tensor is the packed integer zero point (N * G / 2 bytes).
"""
import dataclasses
import os

import torch
import triton
import triton.language as tl

GS = 256


# --------------------------------------------------------------------------------------------- Triton kernels
@triton.jit
def _w4a8_quant_kernel(x_ptr, q_ptr, gs_ptr, s_ptr, amax_ptr, M, K, stride_x, stride_q,
                       G: tl.constexpr, GPAD: tl.constexpr, GSZ: tl.constexpr, PERMUTE: tl.constexpr,
                       HAS_AMAX: tl.constexpr):
    """One row: s = fp16(max(amax / 127, 2^-24)); q = rtne(x / s).clamp(-127, 127) (Meta's spec, true division).
    Stores q (int8; with PERMUTE in the kernel's per-32 K order), gs[g, row] = s * sum_{k in g} q (fp32, exact:
    |sum| < 2^15 and s has 11 significant bits) and s (fp32)."""
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, GPAD * GSZ)
    mask = offs < K
    x = tl.load(x_ptr + row * stride_x + offs, mask=mask, other=0.0).to(tl.float32)
    if HAS_AMAX:  # row max over the full (TP-sharded) row, reduced across ranks by the caller
        amax = tl.load(amax_ptr + row)
    else:
        amax = tl.max(tl.abs(x), 0)
    s = tl.maximum(amax / 127.0, 5.9604644775390625e-08).to(tl.float16).to(tl.float32)
    q = tl.extra.cuda.libdevice.rint(tl.math.div_rn(x, s))
    q = tl.minimum(tl.maximum(q, -127.0), 127.0)
    if PERMUTE:
        # source column 32c + 16h + r (r = 2t + d + 8e) goes to 32c + 16h + 4t + d + 2e
        r = offs % 16
        dst = offs - r + ((r % 8) // 2) * 4 + (r % 2) + 2 * (r // 8)
    else:
        dst = offs
    tl.store(q_ptr + row * stride_q + dst, q.to(tl.int8), mask=mask)
    g = tl.sum(tl.reshape(q, (GPAD, GSZ)), 1)
    goffs = tl.arange(0, GPAD)
    tl.store(gs_ptr + goffs.to(tl.int64) * M + row, g * s, mask=goffs < G)
    tl.store(s_ptr + row, s)


@triton.jit
def _w4a8_correct_kernel(y_ptr, gs_ptr, c_ptr, M, N, stride_y, G: tl.constexpr, BM: tl.constexpr,
                         BN: tl.constexpr):
    """y[m, n] += sum_g gs[g, m] * c[g, n]   (fp32 math, y fp16 in place; gs [G, M], c [G, N] fp32)."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    mm = rm < M
    mn = rn < N
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for g in tl.static_range(G):
        a = tl.load(gs_ptr + g * M + rm, mask=mm, other=0.0)
        c = tl.load(c_ptr + g * N + rn, mask=mn, other=0.0)
        acc += a[:, None] * c[None, :]
    ptrs = y_ptr + rm.to(tl.int64)[:, None] * stride_y + rn[None, :]
    msk = mm[:, None] & mn[None, :]
    y = tl.load(ptrs, mask=msk, other=0.0).to(tl.float32)
    tl.store(ptrs, (y + acc).to(y_ptr.dtype.element_ty), mask=msk)


@triton.jit
def _w4a8_correct_tf_kernel(y_ptr, gs_ptr, s_ptr, zp_ptr, M, N, NP, stride_y, G: tl.constexpr, INT_ZP: tl.constexpr,
                            BM: tl.constexpr, BN: tl.constexpr):
    """Same as _w4a8_correct_kernel, with c[g, n] = (zi - zp) * s (INT_ZP) or (8 - zp) * s computed in fp32 from
    the fp16 kernel's transformed scale / fp zero point ([G, NP], columns permuted within 64-blocks:
    original column 64b + j sits at 64b + 8 * (j % 8) + j // 8)."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    mm = rm < M
    mn = rn < N
    j = rn % 64
    ct = rn - j + 8 * (j % 8) + j // 8
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for g in tl.static_range(G):
        a = tl.load(gs_ptr + g * M + rm, mask=mm, other=0.0)
        sc = tl.load(s_ptr + g * NP + ct, mask=mn, other=0.0).to(tl.float32)
        zp = tl.load(zp_ptr + g * NP + ct, mask=mn, other=0.0).to(tl.float32)
        if INT_ZP:
            zi = tl.minimum(tl.maximum(tl.extra.cuda.libdevice.rint(zp), 0.0), 15.0)
        else:
            zi = 8.0
        acc += a[:, None] * ((zi - zp) * sc)[None, :]
    ptrs = y_ptr + rm.to(tl.int64)[:, None] * stride_y + rn[None, :]
    msk = mm[:, None] & mn[None, :]
    y = tl.load(ptrs, mask=msk, other=0.0).to(tl.float32)
    tl.store(ptrs, (y + acc).to(y_ptr.dtype.element_ty), mask=msk)


def correct_tf_(y, gs, s_t, zp_t, int_zp: bool, bm: int = 64, bn: int = 128, warps: int = 8):
    """In-place correction from the transformed fp16-kernel tensors s_t, zp_t ([G, N_padded] fp16)."""
    m, n = y.shape
    if m:
        _w4a8_correct_tf_kernel[(triton.cdiv(m, bm), triton.cdiv(n, bn))](
            y, gs, s_t, zp_t, m, n, s_t.shape[-1], y.stride(0), gs.shape[0], int_zp, bm, bn, num_warps=warps)
    return y


def quant_rows(x: torch.Tensor, permute: bool = True, amax: torch.Tensor | None = None):
    """x [M, K] fp16/bf16 -> (q int8 [M, K], gs fp32 [G, M], s fp32 [M]). amax: optional fp32 [M] row maxima."""
    m, k = x.shape
    g = triton.cdiv(k, GS)
    q = torch.empty((m, k), dtype=torch.int8, device=x.device)
    gs = torch.empty((g, m), dtype=torch.float32, device=x.device)
    s = torch.empty((m,), dtype=torch.float32, device=x.device)
    if m:
        gpad = triton.next_power_of_2(g)
        _w4a8_quant_kernel[(m,)](x, q, gs, s, amax if amax is not None else s, m, k, x.stride(0), q.stride(0), g,
                                 gpad, GS, permute, amax is not None, num_warps=8 if gpad * GS <= 8192 else 16)
    return q, gs, s


def correct_(y: torch.Tensor, gs: torch.Tensor, c: torch.Tensor, bm: int = 64, bn: int = 128, warps: int = 8):
    m, n = y.shape
    if m:
        _w4a8_correct_kernel[(triton.cdiv(m, bm), triton.cdiv(n, bn))](y, gs, c, m, n, y.stride(0), gs.shape[0],
                                                                       bm, bn, num_warps=warps)
    return y


def kernel_perm(k: int, device=None) -> torch.Tensor:
    """idx such that x_kernel = x[:, idx] (the int8 kernel's K order for the 16-bit layout)."""
    j = torch.arange(k, device=device)
    p = j % 32
    h, pp = p // 16, p % 16
    t, jj = pp // 4, pp % 4
    src = 2 * t + torch.tensor([0, 1, 8, 9], device=device)[jj]
    return j - p + 16 * h + src


# --------------------------------------------------------------------------------------------- int8 layer config
def make_int8_config(fp16_cfg, has_zero_point: bool):
    """LayerConfig of the int8 kernel that reads an fp16 layer's transformed tensors."""
    from humming import dtypes
    from humming.config import LayerConfig

    vals = {f.name: getattr(fp16_cfg, f.name) for f in dataclasses.fields(LayerConfig) if f.init}
    vals.update(a_dtype=dtypes.int8, as_dtype=None, input_quant_mode=None, use_int_weight_scale=False,
                use_f16_weight_layout=True, has_zero_point=has_zero_point, is_fp_zero_point=False,
                use_fused_e8m0_scale=None, use_packed_k_layout=None)
    for k in ("weight_scale_2_type",):
        vals.pop(k, None)
    cfg = LayerConfig(**vals)
    assert cfg.a_dtype == dtypes.int8 and not cfg.use_int_weight_scale and not cfg.use_flat_weight
    assert not cfg.use_ldmatrix_dequant and cfg.use_f16_weight_layout and cfg.is_group_weight_scale
    return cfg


def int_zero_point(zp_fp: torch.Tensor):
    """Untransformed fp zero point zp = -off [N, G] (fp16) -> (zi [N, G] int, packed+transformed humming int zp)."""
    from humming import dtypes
    from humming.transform import transform_humming_zero_point

    zi = zp_fp.float().round().clamp(0, 15).to(torch.int32)
    n, g = zi.shape
    z = zi.t().contiguous().view(g, n // 8, 8)
    packed = torch.zeros(g, n // 8, dtype=torch.int32, device=zi.device)
    for i in range(8):
        packed |= (z[..., i] & 0xF) << (4 * i)
    packed = packed.t().contiguous()  # [N/8, G]
    return zi, transform_humming_zero_point(packed, dtypes.uint4, packed=True)


def untransform_cols(t: torch.Tensor) -> torch.Tensor:
    """Inverse of humming's transform_humming_weight_scale column permutation for [G, N] tensors (fp scales and fp
    zero points): returns [G, N] in natural column order."""
    n = t.shape[-1]
    j = torch.arange(n, device=t.device)
    jj = j % 64
    return t[..., j - jj + 8 * (jj % 8) + jj // 8]


# Tuned int8 tile configs per (N, K) and row range (min, max]; filled from tests/w4a8_bench.py --tune results.
TUNED: dict = {}


def tuning_for(cfg):
    """humming tuning intervals for the int8 kernel of layer config cfg (compact: 1-3 kernels per shape)."""
    from humming.tune import get_heuristics_config

    key = (cfg.shape_n, cfg.shape_k)
    if key in TUNED:
        out = []
        for lo, hi, tile in TUNED[key]:
            c = dict(get_heuristics_config(cfg, max(lo, 512)))
            c.update(tile)
            out.append([lo, hi, c])
        return out
    return [[0, 1 << 30, get_heuristics_config(cfg, 2048)]]
