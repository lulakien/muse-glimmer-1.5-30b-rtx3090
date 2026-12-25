#!/usr/bin/env python3
"""had8 and adaptk must stop, not fall back silently: missing draft schedule, wrong or unsupported weights, NaN / Inf inputs.
  CPU part (torch, no GPU):  python3 tests/test_failsafe.py --cpu
  all, one GPU:              GPU=0 tests/w4a8_run.sh "python3 tests/test_failsafe.py"
Every failure raises; a skipped part is printed and, without --cpu, is an error."""
import os
import subprocess
import sys
import types

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
import torch  # noqa: E402

sys.path[:0] = [os.path.join(REPO, "patches/had8"), HERE]
import muse_had8 as H  # noqa: E402

NAN = float("nan")


def raises(exc, text, fn):
    try:
        fn()
    except exc as e:
        assert text in str(e), f"wrong message: {e}"
        return
    raise AssertionError(f"no {exc.__name__} ({text})")


# --- adaptk: in a child process, on a fake vLLM scheduler
CHILD = r'''
import importlib.util, logging, os, sys, types
sys.path.insert(0, sys.argv[1]); lookup = eval(sys.argv[2])
import adaptk
mod = types.SimpleNamespace(logger=logging.getLogger("t"))
class Scheduler:
    def __init__(self): self.num_spec_tokens, self.dynamic_sd_lookup = 15, lookup
    def update_from_output(self, a, b): pass
mod.Scheduler = Scheduler
if hasattr(adaptk, "_patch_scheduler"): adaptk._patch_scheduler(mod)
print(type(Scheduler().dynamic_sd_lookup).__name__)
'''


def adaptk(env, lookup):
    p = subprocess.run([sys.executable, "-c", CHILD, os.path.join(REPO, "patches/adaptk"), lookup], text=True,
                       capture_output=True, env={**os.environ, "MUSE_ADAPTK": env, "MUSE_ADAPTK_MODEFILE": "",
                                                                 "MUSE_ADAPTK_TABLE": os.path.join(REPO, "patches/adaptk/steptable.json")})
    return p.returncode, p.stdout.strip(), p.stderr


assert adaptk("3/7/11/15", "[0]+[15]*8")[:2] == (0, "AdaptiveK")
rc, _, err = adaptk("3/7/11/15", "None")
assert rc and "SPEC_SCHEDULE=[[1,8,15]]" in err, err
rc, _, err = adaptk("3/7/11", "[0]+[15]*8")
assert rc and "largest K" in err, err
assert adaptk("", "None")[:2] == (0, "NoneType")  # off: vLLM untouched
print("adaptk: ok")


# --- had8 build / self-check logic on fake linears (CPU): INT8 result = fp16 result * (1 + err)
def fake(errs):
    h = H.Had8()
    h.info, h.held, layers = {}, {}, []
    for e in errs:
        m = types.SimpleNamespace(weight=torch.zeros(1), err=e)
        m.quant_method = types.SimpleNamespace(apply=lambda m, x: x)
        h.info[id(m)] = (256, 256, None, None)
        layers.append({"down": m})
    h.linear = lambda role, m, x: x * (1 + m.err)
    return h, layers


h, ls = fake([0.012, 0.014, 0.013])
h._self_check(ls)
for bad, name in ((0.04, "0.04"), (NAN, "nan")):  # not in the first layer
    h, ls = fake([0.012, 0.012, bad])
    raises(RuntimeError, "layer 2 down, relative error " + name, lambda: h._self_check(ls))
lin = types.SimpleNamespace()
model = types.SimpleNamespace(start_layer=0, end_layer=1, layers=[types.SimpleNamespace(
    self_attn=types.SimpleNamespace(qkv_proj=lin, output_gate_proj=lin, o_proj=lin),
    mlp=types.SimpleNamespace(gate_up_proj=lin, down_proj=lin))])
sup, H._supported = H._supported, lambda m: False  # _supported itself needs humming
raises(RuntimeError, "MUSE_HAD8=1, but the weights", lambda: H.Had8.build(model))
H._supported = sup
print("had8 self-check and build: ok")

if not torch.cuda.is_available() or "--cpu" in sys.argv:
    print("SKIPPED: kernel test (no GPU)")
    sys.exit(0 if "--cpu" in sys.argv else 1)

# --- act_kernel + GEMM: NaN / Inf rows, all other rows unchanged
import vllm._custom_ops  # noqa: F401,E402  (registers cutlass_scaled_mm)

for k in (4096, 6656, 9984):
    torch.manual_seed(k)
    x = torch.randn(64, k, device="cuda").half()
    x[7] = 0
    q0, s0 = H.quant(x)
    assert s0.isfinite().all() and float(s0[7]) > 0
    # largest finite fp16 input: the block sum (128 * 65504) must not be taken for an Inf
    assert H.quant(torch.full((2, k), 65504.0, device="cuda").half())[1].isfinite().all()
    y = x.clone()
    bad = {3: [(5, NAN)], 10: [(k - 1, float("inf"))], 20: [(0, float("inf")), (1, -float("inf"))], 63: [(k // 2, NAN)]}
    for r, vs in bad.items():
        for c, v in vs:
            y[r, c] = v
    q1, s1 = H.quant(y)
    mask = torch.zeros(64, dtype=torch.bool, device="cuda")
    mask[list(bad)] = True
    assert torch.equal(s1.isnan()[:, 0], mask), "scale NaN exactly in the bad rows"
    assert torch.equal(q0[~mask], q1[~mask]) and torch.equal(s0[~mask], s1[~mask]), "clean rows changed"
    w8 = torch.randint(-127, 128, (512 * k,), dtype=torch.int8, device="cuda")
    wsc = torch.full((512, 1), 1e-3, device="cuda")
    o0, o1 = H.gemm(q0, s0, w8, wsc, 512, k), H.gemm(q1, s1, w8, wsc, 512, k)
    assert o1[mask].isnan().all(), "NaN lost in cutlass_scaled_mm"
    assert torch.equal(o0[~mask], o1[~mask]) and o0.isfinite().all()
    print(f"act_kernel K={k}: ok")
print("ALL OK")
