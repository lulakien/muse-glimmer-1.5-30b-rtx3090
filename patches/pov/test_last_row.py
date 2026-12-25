"""Control flow of _pov_forward on the CPU, no vLLM and no GPU: a toy 5-layer model with torch stand-ins for the kernels.
LAST_ROW gives the last row and every K/V of the full pass and computes one row in the last MLP; a step whose last part is small
still overlaps. The real kernels need a server: greedy_ref / logprob_ref with MUSE_POV_LAST_ROW=0 and 1.

  CUDA_VISIBLE_DEVICES= python3 patches/pov/test_last_row.py
"""
import os
import sys
import types
from types import SimpleNamespace as NS

os.environ.update(MUSE_POV_ATTN_SPLIT="1", MUSE_POV_SPLITS="2", MUSE_POV_ALIGN="128", MUSE_POV_SMALL_PARTS="1")
import torch
from torch import nn

torch.set_num_threads(2)
torch.manual_seed(0)
torch.set_default_dtype(torch.float64)


def module(name, **attrs):
    m = sys.modules[name] = types.ModuleType(name)
    m.__dict__.update(attrs)
    return m


TP = NS(world_size=1, device_communicator=None)
module("triton", jit=lambda f: f, language=module("triton.language", constexpr=int))
module("vllm")
module("vllm.distributed", get_pp_group=None, tensor_model_parallel_all_reduce=lambda t: t)
module("vllm.distributed.parallel_state", get_tp_group=lambda: TP)
module("vllm.logger", init_logger=lambda n: NS(info=lambda *a: LOG.append(a)))
LOG: list = []
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import muse_pov as P  # noqa: E402

D, Q = 32, 16
rms = lambda x: x / (x.pow(2).mean(-1, keepdim=True) + 1e-6).sqrt()


class Lin(nn.Linear):
    def __init__(self, a, b):
        super().__init__(a, b, bias=False)
        self.rows, self.quant_method = [], NS(apply=lambda m, x: m(x)[0])

    def forward(self, x):
        self.rows.append(x.shape[0])
        return super().forward(x), None


class Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = nn.Module()
        at = self.self_attn
        at.qkv_proj, at.output_gate_proj, at.o_proj = Lin(D, 3 * Q), Lin(D, Q), Lin(Q, D)
        self.mlp = nn.Module()
        self.mlp.gate_up_proj, self.mlp.down_proj, self.mlp.act_fn = Lin(D, 2 * D), Lin(2 * D, D), NS(forward_cuda=torch.tanh)
        for k in ("input", "post_attention", "pre_feedforward", "post_feedforward"):
            setattr(self, k + "_layernorm", object())
        self.kv = None


def attn_part(at, ctx, qkv, positions, a, b, n, mds):
    at.kv[a:b] = qkv[:, Q:]
    q, (k, v) = qkv[:, :Q], at.kv[:b].split(Q, -1)
    s = (q @ k.T).masked_fill(torch.arange(b)[None] > torch.arange(a, b)[:, None], float("-inf"))
    return s.softmax(-1) @ v


def last_kv(at, qkv, positions, n):
    at.kv[:] = qkv[:, Q:]
    return True


def sandwich(x, res, n1, n2):
    x = x[0] + x[1] if isinstance(x, tuple) else x
    y = res + rms(x)
    return y, (rms(y) if n2 is not None else None)


P._pov_norm, P._pov_sandwich, P._pov_gate_mul = lambda x, n: rms(x), sandwich, lambda g, a: g.sigmoid() * a
P._pov_attn_part, P._pov_last_kv, P._pov_split_ctx = attn_part, last_kv, lambda at, n: ("fa",)
model = NS(layers=[Layer() for _ in range(5)], start_layer=0, end_layer=5, aux_hidden_state_layers=(2, 4), _aux_first_local_layer=0,
           _maybe_add_hidden_state=lambda aux, *a: aux, norm=rms)


def run(n, last_row):
    g = torch.Generator().manual_seed(n)
    for l in model.layers:
        l.self_attn.kv = torch.zeros(n, 2 * Q)
        l.mlp.gate_up_proj.rows.clear()
    P.LAST_ROW = last_row
    with torch.no_grad():
        hs, aux = P._pov_forward(model, None, torch.arange(n), torch.randn(n, D, generator=g))
    return hs, aux, [l.self_attn.kv for l in model.layers], [l.mlp.gate_up_proj.rows[:] for l in model.layers]


for n in (129, 136, 192, 256, 500, 1024):
    a, b = run(n, False), run(n, True)
    assert a[0].shape == b[0].shape and torch.allclose(a[0][-1], b[0][-1], atol=1e-12), n
    assert all(torch.equal(x, y) for i in (1, 2) for x, y in zip(a[i], b[i])), n
    assert a[3][:4] == b[3][:4] and sum(a[3][4]) == n and b[3][4] == [1], (n, a[3], b[3])


class CE:  # copy engines with the server's lower bound (hostp7: 100 rows), one rank: the peer's partial is 0
    def __init__(self):
        self.started = 0

    fits = lambda self, x: x.shape[0] > 100
    fits_part = lambda self, x: True

    def start(self, x):
        self.started += 1
        return x

    finish_parts = lambda self, x: (torch.zeros_like(x), x)


for n, small, starts in ((192, True, 20), (192, False, 0), (256, False, 20)):  # 5 layers x 2 parts x 2 all-reduces
    ref = run(n, False)[0]
    TP.world_size, TP.device_communicator, P._POV_SMALL_PARTS = 2, NS(ce_ar=CE()), small
    assert torch.allclose(run(n, False)[0], ref, atol=1e-12) and TP.device_communicator.ce_ar.started == starts, (n, small)
    TP.world_size = 1
print("ALL OK")
