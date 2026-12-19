"""Bitwise + speed check of the mgfuse sandwich-norm kernels against the Inductor kernels they replace.

usage (inside the vLLM image, one GPU, mgfuse_ops.py importable):
  python3 test_norm.py <inductor module with ..._rms_norm_1 and the in/out ..._rms_norm_3> <module with the final-norm _3>
The reference kernels are the exact Triton sources Inductor generated for the served model (torch_compile_cache);
they are imported from a temp file and launched through their CachingAutotuner like the compiled graph does.
"""
import importlib.util
import os
import re
import sys
import tempfile

import torch

sys.path.insert(0, os.environ.get("MGFUSE_DIR", "/mgfuse"))
import mgfuse_ops as K  # noqa: E402

N = 6656
EPS_POST, EPS_PRE = 1e-8, 1e-5


def load_inductor_kernel(path, name, sig_hint=None):
    txt = open(path).read()
    pat = re.compile(rf"^{name} = async_compile\.triton\('{name}', '''(.*?)''', device_str='cuda'\)", re.S | re.M)
    srcs = pat.findall(txt)
    if sig_hint:
        srcs = [s for s in srcs if sig_hint in s]
    assert srcs, f"{name} not found in {path}"
    # the module may come from TP rank 1 (device index baked into triton_meta); run on the local GPU 0
    src = re.sub(r"index=\d+", "index=0", srcs[0])
    d = tempfile.mkdtemp()
    p = os.path.join(d, f"{name}.py")
    open(p, "w").write(src)
    spec = importlib.util.spec_from_file_location(f"ref_{name}_{abs(hash(path))}", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return getattr(m, name)


def ulps(x, y):
    xi = x.view(torch.int16).int() if x.dtype == torch.float16 else x.view(torch.int32).long()
    yi = y.view(torch.int16).int() if y.dtype == torch.float16 else y.view(torch.int32).long()
    return (xi - yi).abs().max().item(), (x != y).sum().item()


def make(m, seed, scale_a, scale_r, outliers):
    g = torch.Generator(device="cuda").manual_seed(seed)
    def rn(*s, sc=1.0):
        return (torch.randn(*s, device="cuda", generator=g) * sc)
    a = rn(m, N, sc=scale_a)
    r0 = rn(m, N, sc=scale_r)
    d = rn(m, N, sc=scale_a)
    if outliers:
        idx = torch.randint(0, N, (8,), device="cuda", generator=g)
        r0[:, idx] *= 40
        a[:, idx[:3]] *= 20
    w = [rn(N, sc=0.5).half() for _ in range(3)] + [(rn(N, sc=0.1) + 1.0).float()]
    return a.half(), r0.clamp(-6e4, 6e4).half(), d.half(), w


def main():
    mod13, modfin = sys.argv[1], sys.argv[2]
    k1 = load_inductor_kernel(mod13, "triton_red_fused__to_copy_add_rms_norm_1")
    k3 = load_inductor_kernel(mod13, "triton_red_fused__to_copy_add_rms_norm_3", "in_out_ptr0")
    k3f = load_inductor_kernel(modfin, "triton_red_fused__to_copy_add_rms_norm_3", "out_ptr3")
    stream = torch.cuda.current_stream().cuda_stream
    bad = 0
    cases = 0
    for m in (1, 2, 3, 8, 11, 16, 64, 333, 2048):
        for seed in range(4 if m <= 64 else 2):
            for scale_a, scale_r, outl in ((1.0, 1.0, False), (0.05, 8.0, True), (30.0, 200.0, True), (3.0, 0.01, False)):
                a, r0, d, (wp, wq, wf, wfin) = make(m, seed, scale_a, scale_r, outl)
                # reference: Inductor kernels
                sumsq = torch.empty((m, 1), dtype=torch.float32, device="cuda")
                h2_ref = torch.empty_like(a)
                k1.run(a, r0, wp, wq, sumsq, h2_ref, m, N, stream=stream)
                abuf = a.clone()
                h_ref = torch.empty_like(a)
                # w_next = wq reused as the next layer's input-norm weight
                k3.run(abuf, d, r0, sumsq, wp, wf, wq, h_ref, m, N, stream=stream)
                r2_ref = abuf
                r2f_ref = torch.empty((m, N), dtype=torch.float32, device="cuda")
                hf_ref = torch.empty_like(a)
                k3f.run(d, r0, a, sumsq, wp, wf, wfin, r2f_ref, hf_ref, m, N, stream=stream)
                # mgfuse ops
                h2, r1 = torch.ops.vllm.mgfuse_sandwich_attn(a, r0, wp, wq, EPS_POST, EPS_PRE)
                r2, h = torch.ops.vllm.mgfuse_sandwich_ff(d, r1, wf, wq, EPS_POST, EPS_PRE, False)
                r2b, hf = torch.ops.vllm.mgfuse_sandwich_ff(d, r1, wf, wfin, EPS_POST, EPS_PRE, True)
                torch.cuda.synchronize()
                res = {"h2": ulps(h2, h2_ref), "r2": ulps(r2, r2_ref), "h": ulps(h, h_ref),
                       "r2(final)": ulps(r2b, r2f_ref.half()), "h(final)": ulps(hf, hf_ref)}
                cases += 1
                if any(v[1] for v in res.values()):
                    bad += 1
                    print(f"MISMATCH m={m} seed={seed} sa={scale_a} sr={scale_r} outl={outl}: {res}")
    print(f"bitwise: {cases - bad}/{cases} cases identical")

    # speed at decode-sized M (CUDA graph replay of 20 back-to-back launches)
    for m in (8, 11, 32, 2048):
        a, r0, d, (wp, wq, wf, wfin) = make(m, 0, 1.0, 4.0, True)
        sumsq = torch.empty((m, 1), dtype=torch.float32, device="cuda")
        h2_ref = torch.empty_like(a)
        abuf = a.clone()
        h_ref = torch.empty_like(a)

        def ref():
            k1.run(a, r0, wp, wq, sumsq, h2_ref, m, N, stream=torch.cuda.current_stream().cuda_stream)
            k3.run(abuf, d, r0, sumsq, wp, wf, wq, h_ref, m, N, stream=torch.cuda.current_stream().cuda_stream)

        def new():
            h2, r1 = torch.ops.vllm.mgfuse_sandwich_attn(a, r0, wp, wq, EPS_POST, EPS_PRE)
            torch.ops.vllm.mgfuse_sandwich_ff(d, r1, wf, wq, EPS_POST, EPS_PRE, False)

        for nm, fn in (("inductor", ref), ("mgfuse", new)):
            for _ in range(3):
                fn()
            torch.cuda.synchronize()
            s = torch.cuda.Stream()
            with torch.cuda.stream(s):
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, stream=s):
                    for _ in range(20):
                        fn()
            torch.cuda.synchronize()
            for _ in range(3):
                g.replay()
            torch.cuda.synchronize()
            e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
            e0.record()
            for _ in range(10):
                g.replay()
            e1.record()
            torch.cuda.synchronize()
            print(f"m={m:5d} {nm:8s}: {e0.elapsed_time(e1) / 200 * 1000:7.2f} us per layer (both sandwich kernels)")


if __name__ == "__main__":
    main()
