"""[mgfuse] Exact decode-path fusions for Muse Glimmer (patches/mgfuse, imported by the mgfuse muse_glimmer.py).

MUSE_FUSE_NORM=1 -- sandwich norms as two custom ops per layer (vllm::mgfuse_sandwich_attn / _ff) instead of the two
Inductor kernels `triton_red_fused__to_copy_add_rms_norm_{1,3}` (grid=(rows,), 3 looped passes over 7 chunks of
1024 lanes each = ~8 us at M=8). The ops compute exactly what those Inductor kernels compute (the *compiled*
numerics, which differ from eager: Inductor does not round the intermediate norm outputs / the post-attention
residual to fp16) and keep Inductor's reduction tree: XBLOCK=1, R0_BLOCK=1024, num_warps=8, per-lane fp32
accumulation over the chunks in order (`acc = where(mask, acc + x*x, acc)`), then `tl.sum` over the 1024 lanes.
Only the schedule changes: every chunk is loaded once and kept in registers across the passes (no reloads, no
loop-carried latency). The kernel source is generated (one statement block per chunk, the same expressions as
Inductor's codegen) and imported from a file, so Triton sees the same op sequence and makes the same FMA
contractions. Bitwise identity vs the Inductor kernels is checked by patches/mgfuse/tools/test_norm.py.

post-attention op: (a = o_proj all-reduce, r0 = residual)
    r1 = r0 + a * rsqrt(sum(a^2)/N + eps_post) * (w_post + 1)          (fp32, NOT rounded; returned for the ff op)
    h2 = fp16(r1 * rsqrt(sum(r1^2)/N + eps_pre) * (w_pre + 1))
post-feedforward op: (d = down_proj all-reduce, r1 from above)
    r2f = r1 + d * rsqrt(sum(d^2)/N + eps_post) * (w_ff + 1);  r2 = fp16(r2f)  (the residual stream)
    next layer: h = fp16(fp16(r2f) * rsqrt(sum(r2f^2)/N + eps) * (w_next + 1))   (variance of the unrounded sum)
    last layer: h = fp16(r2f * rsqrt(sum(r2f^2)/N + eps) * w_final)            (final RMSNorm, fp32 weight)
"""
import hashlib
import importlib.util
import os
import tempfile

import torch

from vllm.utils.torch_utils import direct_register_custom_op

_KERNELS: dict = {}

# Inductor's reduction config for these kernels (size_hints x=2048, r=8192, INNER, >=10 loads+reductions):
# XBLOCK=1, R0_BLOCK=min(8192, MAX_R0_BLOCK=1024), num_warps=R0_BLOCK//128=8, num_stages=1.
_R = 1024
_NUM_WARPS = 8


def _f(x: float) -> str:
    return repr(float(x))


def _gen_sandwich_src(n: int, r: int, eps_post: float, eps_pre: float, eps_next: float) -> str:
    c = (n + r - 1) // r
    nf = _f(n)
    L = []
    a = L.append
    a("import triton\nimport triton.language as tl\n")
    a("from torch._inductor.runtime.triton_helpers import libdevice\n\n")

    # ---------------- post-attention sandwich ----------------
    a("@triton.jit\n")
    a("def mg_sandwich_attn(a_ptr, r_ptr, w1_ptr, w2_ptr, h_ptr, r1_ptr, xnumel):\n")
    a("    xoffset = tl.program_id(0) * 1\n")
    a("    xindex = xoffset + tl.arange(0, 1)[:, None]\n")
    a("    xmask = xindex < xnumel\n")
    a(f"    r0_base = tl.arange(0, {r})[None, :]\n")
    a("    x0 = xindex\n")
    a(f"    acc1 = tl.full([1, {r}], 0, tl.float32)\n")
    for i in range(c):
        a(f"    idx{i} = {i * r} + r0_base\n")
        a(f"    rm{i} = idx{i} < {n}\n")
        a(f"    m{i} = rm{i} & xmask\n")
        a(f"    a{i} = tl.load(a_ptr + (idx{i} + {n}*x0), m{i}, other=0.0).to(tl.float32)\n")
        a(f"    t{i} = a{i} * a{i}\n")
        a(f"    t{i} = tl.broadcast_to(t{i}, [1, {r}])\n")
        a(f"    acc1 = tl.where(m{i}, acc1 + t{i}, acc1)\n")
    a("    s1 = tl.sum(acc1, 1)[:, None]\n")
    a(f"    rs1 = libdevice.rsqrt((s1 / tl.full([1, 1], {nf}, tl.float32)) + tl.full([1, 1], {_f(eps_post)}, tl.float32))\n")
    a(f"    acc2 = tl.full([1, {r}], 0, tl.float32)\n")
    for i in range(c):
        a(f"    q{i} = tl.load(r_ptr + (idx{i} + {n}*x0), m{i}, other=0.0).to(tl.float32)\n")
        a(f"    w{i} = tl.load(w1_ptr + (idx{i}), rm{i}, other=0.0).to(tl.float32)\n")
        a(f"    y{i} = a{i} * rs1\n")
        a(f"    v{i} = w{i} + tl.full([1, 1], 1.0, tl.float32)\n")
        a(f"    y{i} = y{i} * v{i}\n")
        a(f"    p{i} = q{i} + y{i}\n")
        a(f"    u{i} = p{i} * p{i}\n")
        a(f"    u{i} = tl.broadcast_to(u{i}, [1, {r}])\n")
        a(f"    acc2 = tl.where(m{i}, acc2 + u{i}, acc2)\n")
    a("    s2 = tl.sum(acc2, 1)[:, None]\n")
    a(f"    rs2 = libdevice.rsqrt((s2 / tl.full([1, 1], {nf}, tl.float32)) + tl.full([1, 1], {_f(eps_pre)}, tl.float32))\n")
    for i in range(c):
        a(f"    g{i} = tl.load(w2_ptr + (idx{i}), rm{i}, other=0.0).to(tl.float32)\n")
        a(f"    z{i} = p{i} * rs2\n")
        a(f"    g{i} = g{i} + tl.full([1, 1], 1.0, tl.float32)\n")
        a(f"    z{i} = z{i} * g{i}\n")
        a(f"    tl.store(h_ptr + (idx{i} + {n}*x0), z{i}, m{i})\n")
        a(f"    tl.store(r1_ptr + (idx{i} + {n}*x0), p{i}, m{i})\n")
    a("\n\n")

    # ---------------- post-feedforward sandwich (+ next layer's input norm, or the final norm) ----------------
    for final in (False, True):
        name = "mg_sandwich_ff_final" if final else "mg_sandwich_ff"
        a("@triton.jit\n")
        a(f"def {name}(d_ptr, r1_ptr, w3_ptr, w4_ptr, r2_ptr, h_ptr, xnumel):\n")
        a("    xoffset = tl.program_id(0) * 1\n")
        a("    xindex = xoffset + tl.arange(0, 1)[:, None]\n")
        a("    xmask = xindex < xnumel\n")
        a(f"    r0_base = tl.arange(0, {r})[None, :]\n")
        a("    x0 = xindex\n")
        a(f"    acc1 = tl.full([1, {r}], 0, tl.float32)\n")
        for i in range(c):
            a(f"    idx{i} = {i * r} + r0_base\n")
            a(f"    rm{i} = idx{i} < {n}\n")
            a(f"    m{i} = rm{i} & xmask\n")
            a(f"    d{i} = tl.load(d_ptr + (idx{i} + {n}*x0), m{i}, other=0.0).to(tl.float32)\n")
            a(f"    t{i} = d{i} * d{i}\n")
            a(f"    t{i} = tl.broadcast_to(t{i}, [1, {r}])\n")
            a(f"    acc1 = tl.where(m{i}, acc1 + t{i}, acc1)\n")
        a("    s1 = tl.sum(acc1, 1)[:, None]\n")
        a(f"    rs1 = libdevice.rsqrt((s1 / tl.full([1, 1], {nf}, tl.float32)) + tl.full([1, 1], {_f(eps_post)}, tl.float32))\n")
        a(f"    acc2 = tl.full([1, {r}], 0, tl.float32)\n")
        for i in range(c):
            a(f"    q{i} = tl.load(r1_ptr + (idx{i} + {n}*x0), m{i}, other=0.0)\n")
            a(f"    w{i} = tl.load(w3_ptr + (idx{i}), rm{i}, other=0.0).to(tl.float32)\n")
            a(f"    y{i} = d{i} * rs1\n")
            a(f"    v{i} = w{i} + tl.full([1, 1], 1.0, tl.float32)\n")
            a(f"    y{i} = y{i} * v{i}\n")
            a(f"    p{i} = q{i} + y{i}\n")
            a(f"    u{i} = p{i} * p{i}\n")
            a(f"    u{i} = tl.broadcast_to(u{i}, [1, {r}])\n")
            a(f"    acc2 = tl.where(m{i}, acc2 + u{i}, acc2)\n")
            a(f"    tl.store(r2_ptr + (idx{i} + {n}*x0), p{i}, m{i})\n")
        a("    s2 = tl.sum(acc2, 1)[:, None]\n")
        a(f"    rs2 = libdevice.rsqrt((s2 / tl.full([1, 1], {nf}, tl.float32)) + tl.full([1, 1], {_f(eps_next)}, tl.float32))\n")
        for i in range(c):
            if final:
                # final RMSNorm: unrounded sum, fp32 weight, no +1 offset
                a(f"    g{i} = tl.load(w4_ptr + (idx{i}), rm{i}, other=0.0)\n")
                a(f"    z{i} = p{i} * rs2\n")
                a(f"    z{i} = z{i} * g{i}\n")
            else:
                # next layer's GemmaRMSNorm on the fp16-rounded residual (what Inductor reloads from memory)
                a(f"    e{i} = p{i}.to(tl.float16).to(tl.float32)\n")
                a(f"    g{i} = tl.load(w4_ptr + (idx{i}), rm{i}, other=0.0).to(tl.float32)\n")
                a(f"    z{i} = e{i} * rs2\n")
                a(f"    g{i} = g{i} + tl.full([1, 1], 1.0, tl.float32)\n")
                a(f"    z{i} = z{i} * g{i}\n")
            a(f"    tl.store(h_ptr + (idx{i} + {n}*x0), z{i}, m{i})\n")
        a("\n\n")
    return "".join(L)


def _load_module(src: str, tag: str):
    h = hashlib.sha256(src.encode()).hexdigest()[:16]
    d = os.path.join(os.environ.get("MGFUSE_KERNEL_DIR", os.path.join(tempfile.gettempdir(), "mgfuse_kernels")))
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, f"{tag}_{h}.py")
    if not os.path.exists(path):
        tmp = f"{path}.{os.getpid()}.tmp"
        with open(tmp, "w") as f:
            f.write(src)
        os.replace(tmp, path)
    spec = importlib.util.spec_from_file_location(f"mgfuse_{tag}_{h}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def sandwich_kernels(n: int, eps_post: float, eps_pre: float, eps_next: float):
    key = ("sandwich", n, eps_post, eps_pre, eps_next)
    mod = _KERNELS.get(key)
    if mod is None:
        mod = _KERNELS[key] = _load_module(_gen_sandwich_src(n, _R, eps_post, eps_pre, eps_next), "sandwich")
    return mod


# ---------------------------------------------------------------- custom ops
def _sandwich_attn(a: torch.Tensor, residual: torch.Tensor, w_post: torch.Tensor, w_pre: torch.Tensor,
                   eps_post: float, eps_pre: float) -> tuple[torch.Tensor, torch.Tensor]:
    m, n = a.shape
    h = torch.empty_like(a)
    r1 = torch.empty((m, n), dtype=torch.float32, device=a.device)
    if m > 0:
        assert a.is_contiguous() and residual.is_contiguous() and residual.shape == a.shape
        k = sandwich_kernels(n, eps_post, eps_pre, eps_pre)
        k.mg_sandwich_attn[(m,)](a, residual, w_post, w_pre, h, r1, m, num_warps=_NUM_WARPS, num_stages=1)
    return h, r1


def _sandwich_attn_fake(a, residual, w_post, w_pre, eps_post, eps_pre):
    return torch.empty_like(a), torch.empty(a.shape, dtype=torch.float32, device=a.device)


def _sandwich_ff(d: torch.Tensor, r1: torch.Tensor, w_ff: torch.Tensor, w_next: torch.Tensor,
                 eps_post: float, eps_next: float, final: bool) -> tuple[torch.Tensor, torch.Tensor]:
    m, n = d.shape
    r2 = torch.empty_like(d)
    h = torch.empty_like(d)
    if m > 0:
        assert d.is_contiguous() and r1.is_contiguous() and r1.shape == d.shape
        k = sandwich_kernels(n, eps_post, eps_next, eps_next)
        fn = k.mg_sandwich_ff_final if final else k.mg_sandwich_ff
        fn[(m,)](d, r1, w_ff, w_next, r2, h, m, num_warps=_NUM_WARPS, num_stages=1)
    return r2, h


def _sandwich_ff_fake(d, r1, w_ff, w_next, eps_post, eps_next, final):
    return torch.empty_like(d), torch.empty_like(d)


direct_register_custom_op("mgfuse_sandwich_attn", _sandwich_attn, mutates_args=[], fake_impl=_sandwich_attn_fake)
direct_register_custom_op("mgfuse_sandwich_ff", _sandwich_ff, mutates_args=[], fake_impl=_sandwich_ff_fake)


# ---------------------------------------------------------------- qkv + output-gate GEMM tuning tables
_QKVG_TABLES: dict = {}
_QKVG_DP_MAX = int(os.environ.get("MUSE_FUSE_QKVG_DP_MAX", "8"))


def qkvg_tuning_table(n_fused: int, k: int, mode: str, device=None, verbose: bool = False):
    """Humming tuning table (list of [m_lo, m_hi, config]) for the fused [q|k|v|gate] GEMM.

    mode "heur": None (humming's own heuristic table for N=n_fused; stream-K partitions differ from the separate
                 GEMMs, so the fp16 partial-sum rounding points move: not bitwise identical to unfused)
    mode "dp":   the heuristic table with stream-K disabled for M <= _QKVG_DP_MAX (8: the decode/verify sizes where
                 data-parallel tiles are also the fastest; one CTA accumulates each output tile over the full K in
                 fp32 and rounds once, no fp16 partial sums), humming's stream-K configs above that
    mode "dpall": stream-K disabled for every M (analysis only: slower than stream-K for M >= 16)
    """
    if mode == "heur":
        return None
    key = (n_fused, k, mode)
    if key in _QKVG_TABLES:
        return _QKVG_TABLES[key]
    import json as _json

    import vllm.utils.humming as _hm

    base = _json.loads(
        '{"sm_version": 86, "shape_n": 0, "shape_k": 0, "pad_shape_n": 0, "pad_shape_k": 0, "num_experts": 0, '
        '"b_dtype": "uint4", "a_dtype": "float16", "c_dtype": "float16", "bs_dtype": "float16", "as_dtype": null, '
        '"input_quant_mode": "none", "input_scale_group_size": 0, "weight_scale_group_size": 256, '
        '"weight_scale_group_size_n": 0, "weight_scale_type": "group", "weight_scale_2_type": "none", '
        '"use_int_weight_scale": false, "use_fused_e8m0_scale": false, "has_zero_point": true, '
        '"is_fp_zero_point": true, "has_bias": false, "use_packed_k_layout": false}')
    dev = torch.cuda.current_device() if device is None else device
    base["sm_version"] = torch.cuda.get_device_capability(dev)[0] * 10 + torch.cuda.get_device_capability(dev)[1]
    lc = _hm.LayerConfig(**dict(base, shape_n=n_fused, shape_k=k))
    table = _hm.get_heuristics_config(lc, use_f16_accum=False, use_batch_invariant=False, gemm_type="dense",
                                      device=dev)
    if mode not in ("dp", "dpall"):
        raise ValueError(f"unknown qkvg tuning mode {mode}")
    dp_max = 1 << 30 if mode == "dpall" else _QKVG_DP_MAX
    out = []
    for lo, hi, cfg in table:  # intervals (lo, hi]
        if lo < dp_max < hi:  # split the interval at dp_max
            out.append([lo, dp_max, dict(cfg, use_stream_k=False)])
            out.append([dp_max, hi, dict(cfg)])
        elif hi <= dp_max:
            out.append([lo, hi, dict(cfg, use_stream_k=False)])
        else:
            out.append([lo, hi, dict(cfg)])
    if verbose:
        for lo, hi, cfg in out:
            print(f"  [{mode}] m in ({lo},{hi}]: block {cfg['block_shape']} warp {cfg['warp_shape']} "
                  f"streamk {cfg['use_stream_k']} sms {cfg.get('num_sms')} stages {cfg['num_stages']}")
    _QKVG_TABLES[key] = out
    return out


def qkvg_tuning_json(n_fused: int, k: int, mode: str) -> str | None:
    """JSON tuning table for qkvg_apply (computed at model init, outside torch.compile tracing)."""
    import json as _json

    t = qkvg_tuning_table(n_fused, k, mode)
    return None if t is None else _json.dumps(t)


def qkvg_apply(layer: torch.nn.Module, x: torch.Tensor, mode: str, tuning: str | None = None) -> torch.Tensor:
    """[q|k|v|gate] GEMM of the fused MergedColumnParallelLinear. mode "heur": the stock humming apply (humming's
    heuristic table for the fused N). Otherwise the same call as HummingLinearMethod.apply plus an explicit
    tuning table (`tuning`, from qkvg_tuning_json)."""
    if mode == "heur" or tuning is None:
        return layer(x)[0]
    import vllm.utils.humming as _hm
    from vllm.model_executor.utils import get_live_param

    qm = layer.quant_method
    flat = x.reshape(-1, x.size(-1))
    out = _hm.humming_forward(
        qm.layer_config,
        inputs=flat,
        weight=layer.weight,
        weight_scale=get_live_param(layer, "weight_scale"),
        zero_point=get_live_param(layer, "zero_point"),
        bias=get_live_param(layer, "zero_bias"),
        weight_scale_2=get_live_param(layer, "weight_scale_2"),
        input_scale=get_live_param(layer, "input_scale"),
        input_scale_2=get_live_param(layer, "input_scale_2"),
        hadamard_block_size=qm.weight_schema.hadamard_block_size,
        locks=qm.locks,
        compute_config=qm.compute_config,
        tuning_config=tuning,
    )
    return out.view(*x.shape[:-1], out.size(-1))
