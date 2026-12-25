"""[had8] Hadamard-128 INT8 prefill for Muse Glimmer's trained INT4 weights (patches/had8, MUSE_HAD8=1).

y = x W^T = (x H)(W H)^T / 128 with the 128-point Walsh-Hadamard matrix H. Rotated activations and weights have no
outliers, so plain symmetric INT8 (per token / per output row) is accurate, and the GEMM runs in vLLM's own CUTLASS
INT8 kernel (cutlass_scaled_mm) or, for long parts, in had8_gemm.cu (another tile, same bits). There is no second
weight copy: each layer's packed uint4 codes are expanded into a scratch buffer right before the layer's first prefill part and reused by the
other parts. The codes are small integers, so the transform is exact integer arithmetic (had8.cu).

Idea (Hadamard-128 W8A8 prefill next to W4A16 decode, one scratch slot per layer role): kats1123, issue 1 of
github.com/lulakien/muse-glimmer-1.5-30b-rtx3090.
"""
import ctypes
import hashlib
import logging
import os
import subprocess

import torch

logger = logging.getLogger("vllm.muse_had8")
_LIB = _GEMM = None
_WS = {}  # workspace bytes per GEMM shape


def _build(name, extra=()):
    """<name>.cu compiled with the image's nvcc for this GPU; cached under HAD8_CACHE_DIR by source hash."""
    src = os.path.join(os.path.dirname(os.path.abspath(__file__)), f"{name}.cu")
    major, minor = torch.cuda.get_device_capability()
    flags = ["-O3", "-std=c++17", "-shared", "-Xcompiler", "-fPIC", "-cudart", "shared", f"-arch=sm_{major}{minor}", *extra]
    with open(src, "rb") as f:
        key = hashlib.sha256(f.read() + " ".join([*flags, str(torch.version.cuda)]).encode()).hexdigest()[:16]
    cache = os.environ.get("HAD8_CACHE_DIR", "/root/.cache/had8")
    os.makedirs(cache, exist_ok=True)
    so = os.path.join(cache, f"{name}_{key}.so")
    if not os.path.exists(so):
        tmp = f"{so}.{os.getpid()}.tmp"
        r = subprocess.run([os.environ.get("NVCC", "/usr/local/cuda/bin/nvcc"), *flags, "-o", tmp, src],
                           stderr=subprocess.PIPE, text=True, errors="replace")
        if r.returncode:  # only then: the CUTLASS headers alone print thousands of warning lines
            errors = [l for l in r.stderr.splitlines() if "error" in l] or r.stderr.splitlines()
            raise RuntimeError(f"[had8] nvcc failed on {name}.cu ({r.returncode}):\n" + "\n".join(errors[-20:]))
        os.replace(tmp, so)
    return ctypes.CDLL(so)


def lib():
    global _LIB
    if _LIB is None:
        _LIB = _build("had8")
        _LIB.had8_error.restype = ctypes.c_char_p
    return _LIB


# our CUTLASS tile is faster than vLLM's from this many rows on (bit-identical); 0 = always vLLM's kernel
GEMM_MIN_ROWS = int(os.environ.get("MUSE_HAD8_GEMM_MIN_ROWS", "1024"))


def gemm_lib():
    global _GEMM
    if _GEMM is None:
        import flashinfer

        inc = os.path.join(os.path.dirname(flashinfer.__file__), "data", "cutlass", "include")
        _GEMM = _build("had8_gemm", ("-I", inc))
    return _GEMM


def _p(t):
    return ctypes.c_void_p(t.data_ptr() if t is not None else None)


def _stream():
    return ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)


def _check(rc):
    if rc:
        raise RuntimeError(f"[had8] CUDA error {rc}: {lib().had8_error(rc).decode()}")


def weight_scale(w, s, zp, n, k):
    """Per-row absolute maximum of W H (fp32 [N]) of a packed uint4 weight in humming's 16-bit-activation layout."""
    m = torch.empty((n, k // 128), dtype=torch.float32, device=w.device)
    _check(lib().had8_weight(_p(w), _p(s), _p(zp), None, _p(m), n, k, 1, _stream()))
    return m.amax(1).clamp_min(1e-20)


def expand(w, s, zp, inv, out, n, k):
    """out[:N*K] (int8) = rint(W H * inv[:, None])."""
    _check(lib().had8_weight(_p(w), _p(s), _p(zp), _p(inv), _p(out), n, k, 0, _stream()))


def quant(x):
    """x [M, K] fp16 -> (int8 [M, K] of x H, fp32 token scale [M, 1] including the 1/128 of H H)."""
    m, k = x.shape
    assert x.dtype == torch.float16 and k % 128 == 0 and k <= 128 * 1024
    q = torch.empty((m, k), dtype=torch.int8, device=x.device)
    sc = torch.empty((m, 1), dtype=torch.float32, device=x.device)
    _check(lib().had8_act(_p(x), _p(q), _p(sc), m, k, x.stride(0), _stream()))
    return q, sc


def gemm(q, sc, w8, wscale, n, k, dtype=torch.float16, own=None):
    m = q.shape[0]
    out = torch.empty((m, n), dtype=dtype, device=q.device)
    if own is None:
        own = 0 < GEMM_MIN_ROWS <= m and dtype == torch.float16
    if not own:
        torch.ops._C.cutlass_scaled_mm(out, q, w8[: n * k].view(n, k).t(), sc, wscale, None)
        return out
    args = (_p(q), _p(w8), _p(sc), _p(wscale), _p(out), m, n, k)
    if (m, n, k) not in _WS:
        need = ctypes.c_size_t(0)
        gemm_lib().had8_gemm(*args, None, ctypes.byref(need), _stream())
        _WS[m, n, k] = need.value
    ws = torch.empty(_WS[m, n, k], dtype=torch.uint8, device=q.device) if _WS[m, n, k] else None
    rc = gemm_lib().had8_gemm(*args, _p(ws), None, _stream())
    if rc:
        raise RuntimeError(f"[had8] INT8 GEMM {m}x{n}x{k} failed ({rc})")
    return out


MAX_ERR = 0.025  # boot self-check limit
ALL_ROLES = ("qkv", "gate", "o", "gate_up", "down")
ROLES = tuple(r for r in os.environ.get("MUSE_HAD8_ROLES", "").replace("/", " ").split() if r) or ALL_ROLES
assert set(ROLES) <= set(ALL_ROLES), f"MUSE_HAD8_ROLES: subset of {'/'.join(ALL_ROLES)}"


def _role_layers(layer):
    at, mlp = layer.self_attn, layer.mlp
    # mgfuse's fused attention projection (qkvg_proj) has no qkv_proj/output_gate_proj: MLP and o roles only
    every = {"qkv": (at, "qkv_proj"), "gate": (at, "output_gate_proj"), "o": (at, "o_proj"),
             "gate_up": (mlp, "gate_up_proj"), "down": (mlp, "down_proj")}
    return {r: getattr(*every[r]) for r in ROLES}


def _supported(m):
    """uint4 weights, gs256, fp16 scales and fp zero points in humming's 16-bit-activation layout, no padding."""
    from humming import dtypes

    cfg = getattr(getattr(m, "quant_method", None), "layer_config", None)
    zp, ws = getattr(m, "zero_point", None), getattr(m, "weight_scale", None)
    return (cfg is not None and cfg.a_dtype == dtypes.float16 and cfg.b_dtype == dtypes.uint4
            and cfg.has_zero_point and cfg.is_fp_zero_point and cfg.weight_scale_group_size == 256
            and cfg.pad_shape_k == 0 and cfg.pad_shape_n == 0 and not cfg.has_bias
            and cfg.shape_n % 64 == 0 and cfg.shape_k % 256 == 0
            and zp is not None and ws is not None and zp.dtype == ws.dtype == torch.float16
            and tuple(ws.shape) == tuple(zp.shape) == (cfg.shape_k // 256, cfg.shape_n)
            and m.weight.numel() * m.weight.element_size() * 2 == cfg.shape_n * cfg.shape_k)


class Had8:
    """Per-model state: the per-row INT8 scales of every decoder linear and one scratch weight slot per role."""

    @classmethod
    def build(cls, model):
        layers = [_role_layers(l) for l in model.layers[model.start_layer:model.end_layer]]
        bad = [r for l in layers for r, m in l.items() if not _supported(m)]
        if bad or not layers:
            raise RuntimeError(f"[had8] MUSE_HAD8=1, but the weights are not uint4 gs256 fp16-scale humming tensors "
                               f"({sorted(set(bad)) or 'no layers'}); set MUSE_HAD8=0 for the fp16 prefill")
        self = cls()
        self.info, self.slots, self.held, self.errs, self.check = {}, {}, {}, {}, 0
        sizes = {}
        for l in layers:
            for role, m in l.items():
                cfg = m.quant_method.layer_config
                n, k = cfg.shape_n, cfg.shape_k
                mx = weight_scale(m.weight, m.weight_scale, m.zero_point, n, k)
                self.info[id(m)] = (n, k, 127.0 / mx, (mx / 127.0).view(-1, 1))
                sizes[role] = n * k
        # pov with one part per chunk calls every linear once: one buffer for all roles (MUSE_POV_SPLITS=1, 1 GPU)
        share = os.environ.get("MUSE_POV_SPLITS") == "1" and not os.environ.get("MUSE_POV_PARTS")
        bufs = {r: torch.empty(max(sizes.values()) if share else z, dtype=torch.int8, device=m.weight.device)
                for r, z in (list(sizes.items())[:1] if share else sizes.items())}
        self.slots = {r: (next(iter(bufs.values())) if share else bufs[r]) for r in sizes}
        self._self_check(layers)
        self.check = int(os.environ.get("MUSE_HAD8_CHECK", "0"))
        mib = sum(t.numel() for t in bufs.values()) / 2**20
        logger.info("[had8] Hadamard-128 INT8 prefill on: %d linears (%s), scratch %.0f MiB", len(self.info), "/".join(ROLES), mib)
        return self

    def _self_check(self, layers):
        """Every weight once against the fp16 kernel on 64 random rows: 1.2-1.3% relative error expected in every layer."""
        worst = {}
        for i, roles in enumerate(layers):
            for role, m in roles.items():
                g = torch.Generator(device=m.weight.device).manual_seed(i)
                x = torch.randn(64, self.info[id(m)][1], device=m.weight.device, generator=g).half()
                y, r = self.linear(role, m, x).float(), m.quant_method.apply(m, x).float()
                err = float((y - r).norm() / r.norm())
                if not err < MAX_ERR:  # also true for NaN, which max() below would drop
                    raise RuntimeError(f"[had8] self-check failed: layer {i} {role}, relative error {err:.3g} "
                                       f"vs the fp16 kernel (limit {MAX_ERR})")
                worst[role] = max(worst.get(role, (0.0, 0)), (err, i))
        if GEMM_MIN_ROWS > 0:  # had8_gemm.cu must give vLLM's bits; one matrix per role
            for role, m in layers[0].items():
                n, k, _, wsc = self.info[id(m)]
                g = torch.Generator(device=m.weight.device).manual_seed(0)
                q, sc = quant(torch.randn(GEMM_MIN_ROWS + 384, k, device=m.weight.device, generator=g).half())
                w8 = self._expanded(role, m)
                if not torch.equal(gemm(q, sc, w8, wsc, n, k, own=True), gemm(q, sc, w8, wsc, n, k, own=False)):
                    raise RuntimeError(f"[had8] had8_gemm.cu differs from cutlass_scaled_mm ({role}); MUSE_HAD8_GEMM_MIN_ROWS=0 "
                                       "switches it off")
            logger.info("[had8] own INT8 GEMM tile from %d rows on, bit-identical to cutlass_scaled_mm", GEMM_MIN_ROWS)
        self.reset()
        logger.info("[had8] self-check over %d weights: worst relative error %s", len(self.info),
                    ", ".join(f"{r} {e:.4f} (layer {i})" for r, (e, i) in worst.items()))

    def reset(self):
        self.held.clear()

    def _expanded(self, role, m):
        n, k, inv, _ = self.info[id(m)]
        w8 = self.slots[role]
        if self.held.get(id(w8)) != id(m):
            expand(m.weight, m.weight_scale, m.zero_point, inv, w8, n, k)
            self.held[id(w8)] = id(m)
        return w8

    def prepare(self, layer):
        """[embexp] Expand this layer's MLP weights now instead of at their first GEMM. Call it when the previous
        layer's MLP GEMMs are already queued on this stream. Does nothing when roles share a buffer: the second
        expansion would overwrite the first."""
        if len({id(b) for b in self.slots.values()}) < len(self.slots):
            return
        for role, m in (("gate_up", layer.mlp.gate_up_proj), ("down", layer.mlp.down_proj)):
            if role in self.slots:
                self._expanded(role, m)

    def linear(self, role, m, x, q=None):
        """m(x) without communication: x [M, K] fp16 -> [M, N] fp16. q: quant(x) if already computed. Roles left out
        of MUSE_HAD8_ROLES run the fp16 kernel."""
        if role not in self.slots:
            return m.quant_method.apply(m, x)
        n, k, _, wsc = self.info[id(m)]
        w8 = self._expanded(role, m)
        y = gemm(*(q or quant(x)), w8, wsc, n, k)
        if self.check > 0:
            self._compare(role, m, x, y)
        return y

    def _compare(self, role, m, x, y):
        """MUSE_HAD8_CHECK=n: relative error vs the fp16 kernel on the first n real prefill calls, logged per role."""
        r = m.quant_method.apply(m, x).float()
        amax = x.float().abs().amax(1) / x.float().pow(2).mean(1).sqrt()
        self.errs.setdefault(role, []).append((float((y.float() - r).norm() / r.norm()), float(amax.median())))
        self.check -= 1
        if self.check == 0:
            for role, e in self.errs.items():
                v = sorted(a for a, _ in e)
                logger.info("[had8] real prefill, %s: relative error median %.4f p90 %.4f max %.4f (input peak/rms %.0f)",
                            role, v[len(v) // 2], v[len(v) * 9 // 10], v[-1], sorted(b for _, b in e)[len(e) // 2])
