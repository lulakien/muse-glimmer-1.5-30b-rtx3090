"""[hostpf] How much faster is a decode-size humming GEMM (M=8, fp16, Meta-format uint4 gs256 with fp zero point,
i.e. the served layout) when part of its weights was prefetched into L2 during the preceding all-reduce?

Per shape, a CUDA graph runs: flush L2 (write 32 MB) -> [prefetch kernel on a weight range] -> spin ~25 us (stands in
for the all-reduce) -> GEMM; minus the same graph without the GEMM. Ranges tried: none, the first X MB of the weight
tensor, the last 4 MB, the whole tensor, weight + scales/zero points. One GPU.

  flock /tmp/qwen4-gpu.lock docker run --rm --gpus '"device=0"' -e HOSTAR_BUILD_DIR=/build \
    -v $HOME/.cache/muse-glimmer/hostar2-test-build:/build -v $PWD/patches/hostar2:/hostar \
    --entrypoint python3 $IMAGE /hostar/probe_l2pf.py
"""
import os
import sys

import torch
from torch.utils.cpp_extension import load_inline
from humming.layer import HummingLayer

GS = 256
SRC = r"""
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
__global__ void pf_kernel(const char* p0, int64_t n0, const char* p1, int64_t n1, int delay_ns) {
  if (delay_ns) __nanosleep(delay_ns);
  const int64_t stride = (int64_t)gridDim.x * blockDim.x * 128;
  for (int64_t off = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) * 128; off < n0; off += stride)
    asm volatile("prefetch.global.L2 [%0];" :: "l"(p0 + off));
  for (int64_t off = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) * 128; off < n1; off += stride)
    asm volatile("prefetch.global.L2 [%0];" :: "l"(p1 + off));
}
__global__ void spin_kernel(int64_t ns) {
  unsigned long long t0; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
  while (true) { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); if (t - t0 > (unsigned long long)ns) break; }
}
void pf(int64_t p0, int64_t n0, int64_t p1, int64_t n1, int64_t blocks, int64_t delay_ns) {
  pf_kernel<<<blocks, 256, 0, c10::cuda::getCurrentCUDAStream()>>>((const char*)p0, n0, (const char*)p1, n1, (int)delay_ns);
}
void spin(int64_t ns) { spin_kernel<<<1, 32, 0, c10::cuda::getCurrentCUDAStream()>>>(ns); }
"""
CPP = "void pf(int64_t p0, int64_t n0, int64_t p1, int64_t n1, int64_t blocks, int64_t delay_ns);\nvoid spin(int64_t ns);"


def meta_quant(w):
    n, k = w.shape
    g = w.float().view(n, k // GS, GS)
    lo, hi = g.amin(-1), g.amax(-1)
    span = torch.where(hi - lo > 0, hi - lo, hi.abs())
    s = (span / 15.0).clamp_min(2 ** -24).half()
    off = (lo / s.float()).half()
    q = torch.round(g / s.float()[..., None] - off.float()[..., None]).clamp(0, 15).to(torch.uint8).view(n, k)
    return q, s, off


def pack(q):
    return (q[:, 0::2] | (q[:, 1::2] << 4)).contiguous().view(torch.int32)


def build(n, k):
    w = torch.randn(n, k, device="cuda") * 0.02
    q, s, off = meta_quant(w)
    wc = {"dtype": "uint4", "group_size": GS, "has_zero_point": True, "is_fp_zero_point": True}
    L = HummingLayer(shape_n=n, shape_k=k, weight_config=wc, input_config=None, torch_dtype=torch.float16).cuda()
    L.load_from_tensors({"weight": pack(q), "weight_scale": s, "zero_point": (-off).half()})
    L.transform()
    return L


def main():
    bd = os.environ.get("HOSTAR_BUILD_DIR", "/tmp/b"); os.makedirs(bd, exist_ok=True)
    ext = load_inline("l2pf_probe", CPP, cuda_sources=SRC, functions=["pf", "spin"], build_directory=bd,
                      extra_cuda_cflags=["-O3", "-gencode=arch=compute_86,code=sm_86"])
    torch.manual_seed(0)
    flush = torch.empty(32 << 20, dtype=torch.uint8, device="cuda")
    shapes = [(2304, 6656, "qkv"), (2048, 6656, "gate"), (19968, 6656, "gate_up"), (6656, 9984, "down"),
              (6656, 2048, "o_proj")]
    for n, k, name in shapes:
        L = build(n, k)
        x = torch.randn(8, k, device="cuda", dtype=torch.float16)
        L(x); torch.cuda.synchronize()
        params = {nm: p for nm, p in L.named_parameters()} | {nm: b for nm, b in L.named_buffers()}
        desc = ", ".join(f"{nm} {tuple(t.shape)} {t.dtype} {t.numel() * t.element_size() / 2**20:.2f} MB"
                         for nm, t in params.items() if t.numel() > 1)
        wt = [t for nm, t in params.items() if nm.endswith("weight") and t.numel() > 1][0]
        extras = [t for nm, t in params.items() if t.numel() > 1 and t.data_ptr() != wt.data_ptr()]
        wb = wt.numel() * wt.element_size()
        wp = wt.data_ptr()
        ex = max(extras, key=lambda t: t.numel()) if extras else None
        MB = 1 << 20
        cases = [("none", None), ("first 2MB", (wp, 2 * MB, 0, 0)), ("first 4MB", (wp, 4 * MB, 0, 0)),
                 ("first 5MB", (wp, 5 * MB, 0, 0)), ("last 4MB", (wp + max(0, wb - 4 * MB), min(wb, 4 * MB), 0, 0)),
                 ("whole weight", (wp, wb, 0, 0))]
        if ex is not None:
            cases.append(("first 4MB + largest extra", (wp, 4 * MB, ex.data_ptr(), ex.numel() * ex.element_size())))
        cases.append(("warm (GEMM twice, no flush)", "warm"))
        print(f"\n{name} [{n}x{k}] M=8: {desc}")
        for label, rng in cases:
            def body(with_gemm):
                if rng != "warm":
                    flush.fill_(1)
                    if rng is not None:
                        ext.pf(*rng, 64, 0)
                else:
                    L(x)
                ext.spin(25000)
                if with_gemm:
                    L(x)
            ts = []
            for with_gemm in (False, True):
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    body(with_gemm)
                g.replay(); torch.cuda.synchronize()
                it = 200
                e0 = [torch.cuda.Event(enable_timing=True) for _ in range(it)]
                e1 = [torch.cuda.Event(enable_timing=True) for _ in range(it)]
                for i in range(it):
                    e0[i].record(); g.replay(); e1[i].record()
                torch.cuda.synchronize()
                t = sorted(a.elapsed_time(b) * 1e3 for a, b in zip(e0, e1))
                ts.append(t[it // 2])
            print(f"  {label:30s} GEMM {ts[1] - ts[0]:6.2f} us")
        del L
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
