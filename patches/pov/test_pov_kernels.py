"""Standalone check of the pov Triton kernels against the stock (native vLLM IR) ops, one GPU.

flock /tmp/qwen4-gpu.lock docker run --rm --gpus device=0 -e MUSE_PREFILL_OVERLAP=1 -v $PWD/patches/pov:/pov:ro \
  --entrypoint python3 $IMAGE /pov/test_pov_kernels.py
"""
import torch

import muse_pov as mg  # /pov is this script's directory, first on sys.path
from vllm import ir
from types import SimpleNamespace

torch.manual_seed(0)
dev = "cuda"
dt = torch.float16
N, M = 6656, 2048
native_rms = ir.ops.rms_norm.impls["native"].impl_fn
native_rope = ir.ops.rotary_embedding.impls["native"].impl_fn


def report(name, a, b):
    d = (a.float() - b.float()).abs()
    ulp = (a != b).float().mean().item()
    print(f"{name:28s} max|d|={d.max().item():.3e} mean|d|={d.mean().item():.3e} "
          f"differing={ulp * 100:.3f}% (max|ref|={b.float().abs().max().item():.2f})")
    assert d.max().item() <= 2e-3 * max(1.0, b.float().abs().max().item()), name


def gnorm(eps):  # the GemmaRMSNorm attributes the kernels read (a CustomOp needs a vLLM config)
    return SimpleNamespace(weight=(torch.randn(N, device=dev) * 0.3).to(dt), variance_epsilon=eps)


class Rope:  # vLLM's default RotaryEmbedding cache: [max_pos, rot] = cat(cos, sin), in the activation dtype
    is_neox_style, head_size = True, 128

    def __init__(self, theta=500000.0, max_pos=1 << 20, rot=128):
        inv = 1.0 / (theta ** (torch.arange(0, rot, 2, dtype=torch.float) / rot))
        f = torch.outer(torch.arange(max_pos, dtype=torch.float), inv)
        self.cache = torch.cat((f.cos(), f.sin()), dim=-1).to(dt).to(dev)

    def _match_cos_sin_cache_dtype(self, q):
        return self.cache


def stock_gemma(x, m):
    return native_rms(x, m.weight.float() + 1.0, m.variance_epsilon)


n1, n2 = gnorm(1e-8), gnorm(1e-5)
x = (torch.randn(M, N, device=dev) * 30).to(dt)
res = (torch.randn(M, N, device=dev) * 100).to(dt)

report("gemma norm", mg._pov_norm(x, n2), stock_gemma(x, n2))
r, out = mg._pov_sandwich(x, res, n1, n2)
r_ref = res + stock_gemma(x, n1)
report("sandwich residual", r, r_ref)
report("sandwich second norm", out, stock_gemma(r_ref, n2))
# fused all-reduce add: (peer, own) partials summed (one rounding) inside the kernel
xa = (torch.randn(M, N, device=dev) * 20).to(dt)
xb = (x.float() - xa.float()).to(dt)
r3, out3 = mg._pov_sandwich((xa, xb), res, n1, n2)
r3_ref, out3_ref = mg._pov_sandwich(xa + xb, res, n1, n2)
assert torch.equal(r3, r3_ref) and torch.equal(out3, out3_ref), "fused add differs from add_ + sandwich"
print("sandwich with fused partial-sum add: bit-identical to add_ then sandwich")
g = (torch.randn(M, 2048, device=dev) * 3).to(dt)
att = torch.randn(M, 2048, device=dev).to(dt)
report("sigmoid(gate) * attn", mg._pov_gate_mul(g, att), torch.sigmoid(g) * att)
r2, none = mg._pov_sandwich(x, res, n1, None)
assert none is None
report("sandwich (no second)", r2, r_ref)

# qk norm (+ rope) on a qkv tile with the per-rank Muse shapes (16 q heads, 1 kv head, head 128)
NQ, NK, D = 16, 1, 128


class At:  # the attributes _pov_attn_core reads
    head_dim, num_heads, num_kv_heads = D, NQ, NK
    q_size, kv_size = NQ * D, NK * D
    scale_query_by = 3.87

    class qk_norm:
        variance_epsilon = 1e-5


for use_rope in (False, True):
    at = At()
    at.rotary_emb = Rope() if use_rope else None
    qkv = (torch.randn(M, (NQ + 2 * NK) * D, device=dev) * 4).to(dt)
    pos = torch.randint(0, 300000, (M,), device=dev, dtype=torch.int64)
    captured = {}
    at.attn = lambda q, k, v: captured.update(q=q, k=k, v=v)
    mg._pov_attn_core(at, qkv, pos)
    q, k, v = qkv.split([at.q_size, at.kv_size, at.kv_size], dim=-1)
    q_ref = native_rms(q.reshape(-1, D), None, 1e-5).reshape(-1, at.q_size) * at.scale_query_by
    k_ref = native_rms(k.reshape(-1, D), None, 1e-5).reshape(-1, at.kv_size)
    if use_rope:
        cs = at.rotary_emb._match_cos_sin_cache_dtype(q_ref)
        q_ref, k_ref = native_rope(pos, q_ref, k_ref, D, cs, True)
    report(f"q (rope={use_rope})", captured["q"], q_ref)
    report(f"k (rope={use_rope})", captured["k"], k_ref)
    assert torch.equal(captured["v"], v)
print("bounds 2048:", mg._pov_bounds(2048), " 1500:", mg._pov_bounds(1500))
print("ALL OK")
