"""[hostar2] what the SMs can push through PCIe to/from mapped pinned host memory (one 3090, then both at once):
write-only, read-only (volatile 16-byte loads, U in flight per thread) and write+read at the same time, for
104 KB-1 MB, several CTA counts; plus the copy engines for reference.

  flock /tmp/qwen4-gpu.lock docker run --rm --gpus '"device=0,1"' --ipc=host -e HOSTAR_BUILD_DIR=/build \
    -v $HOME/.cache/muse-glimmer/hostar2-test-build:/build -v $PWD/patches/hostar2:/hostar \
    --entrypoint python3 $IMAGE /hostar/probe_pcie.py
"""
import ctypes
import os
import sys

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.utils.cpp_extension import load_inline

SRC = r"""
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
// mode 0: write n bytes to host; 1: read n bytes from host; 2: CTAs [0, nb/2) write, [nb/2, nb) read (each n bytes)
template <int U>
__global__ void probe(uint4* host_w, const uint4* host_r, uint4* dev, int64_t nvec, int mode, int* sink) {
  int b = blockIdx.x, nb = gridDim.x;
  int role = mode;
  if (mode == 2) { role = b < nb / 2 ? 0 : 1; if (role == 1) b -= nb / 2; nb /= 2; }
  const int64_t stride = (int64_t)nb * blockDim.x;
  if (role == 0) {
    for (int64_t i = (int64_t)b * blockDim.x + threadIdx.x; i < nvec; i += stride) host_w[i] = dev[i];
    __threadfence_system();
  } else {
    unsigned acc = 0;
    for (int64_t i0 = (int64_t)b * blockDim.x + threadIdx.x; i0 < nvec; i0 += stride * U) {
      uint4 p[U];
#pragma unroll
      for (int u = 0; u < U; ++u) {
        int64_t i = i0 + (int64_t)u * stride;
        if (i < nvec) asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];"
                                   : "=r"(p[u].x), "=r"(p[u].y), "=r"(p[u].z), "=r"(p[u].w) : "l"(host_r + i));
        else p[u] = make_uint4(0, 0, 0, 0);
      }
#pragma unroll
      for (int u = 0; u < U; ++u) acc += p[u].x ^ p[u].w;
    }
    if (acc == 0x12345678u) sink[0] = acc;
  }
}
void run(int64_t hw, int64_t hr, torch::Tensor dev, int64_t nbytes, int64_t mode, int64_t blocks, int64_t threads,
         int64_t unroll, torch::Tensor sink) {
  auto st = c10::cuda::getCurrentCUDAStream();
  int64_t nvec = nbytes / 16;
  auto* w = reinterpret_cast<uint4*>(hw); auto* r = reinterpret_cast<const uint4*>(hr);
  auto* d = reinterpret_cast<uint4*>(dev.data_ptr()); auto* s = sink.data_ptr<int>();
  if (unroll >= 8) probe<8><<<blocks, threads, 0, st>>>(w, r, d, nvec, (int)mode, s);
  else if (unroll >= 4) probe<4><<<blocks, threads, 0, st>>>(w, r, d, nvec, (int)mode, s);
  else probe<1><<<blocks, threads, 0, st>>>(w, r, d, nvec, (int)mode, s);
}
"""
CPP = ("void run(int64_t hw, int64_t hr, torch::Tensor dev, int64_t nbytes, int64_t mode, int64_t blocks, "
       "int64_t threads, int64_t unroll, torch::Tensor sink);")


def med(fn, it=200):
    e0 = [torch.cuda.Event(enable_timing=True) for _ in range(it)]
    e1 = [torch.cuda.Event(enable_timing=True) for _ in range(it)]
    for i in range(it):
        e0[i].record(); fn(); e1[i].record()
    torch.cuda.synchronize()
    t = sorted(a.elapsed_time(b) * 1e3 for a, b in zip(e0, e1))
    return t[len(t) // 2]


def worker(rank, world, both):
    os.environ["MASTER_ADDR"] = "127.0.0.1"; os.environ["MASTER_PORT"] = "29571"
    torch.cuda.set_device(rank)
    dist.init_process_group("gloo", rank=rank, world_size=world)
    bd = os.environ.get("HOSTAR_BUILD_DIR", "/tmp/b"); os.makedirs(bd, exist_ok=True)
    if rank == 0:
        ext = load_inline("pcie_probe", CPP, cuda_sources=SRC, functions=["run"], build_directory=bd,
                          extra_cuda_cflags=["-O3", "-gencode=arch=compute_86,code=sm_86"])
    dist.barrier()
    if rank != 0:
        ext = load_inline("pcie_probe", CPP, cuda_sources=SRC, functions=["run"], build_directory=bd,
                          extra_cuda_cflags=["-O3", "-gencode=arch=compute_86,code=sm_86"])
    size = 4 << 20
    hw = torch.empty(size, dtype=torch.uint8).pin_memory()
    hr = torch.empty(size, dtype=torch.uint8).pin_memory()
    # pinned tensors from the caching host allocator are mapped (UVA), so their address works on the device
    dev = torch.empty(size, dtype=torch.uint8, device="cuda")
    sink = torch.zeros(1, dtype=torch.int32, device="cuda")
    rows = []
    for nbytes in (106496, 212992, 1 << 20):
        for mode in (0, 1, 2):
            for blocks, threads, unroll in ((4, 256, 1), (8, 256, 1), (16, 256, 1), (16, 256, 4), (32, 256, 4),
                                            (64, 256, 4), (32, 512, 8)):
                fn = lambda: ext.run(hw.data_ptr(), hr.data_ptr(), dev, nbytes, mode, blocks, threads, unroll, sink)
                fn(); torch.cuda.synchronize()
                if both:
                    dist.barrier()
                t = med(fn)
                rows.append((nbytes, mode, blocks, threads, unroll, t))
    # copy engines
    ce = []
    for nbytes in (106496, 1 << 20):
        d2h = lambda: hw[:nbytes].copy_(dev[:nbytes], non_blocking=True)
        h2d = lambda: dev[:nbytes].copy_(hr[:nbytes], non_blocking=True)
        d2h(); h2d(); torch.cuda.synchronize()
        if both:
            dist.barrier()
        ce.append((nbytes, med(d2h), med(h2d)))
    if rank == 0:
        print(f"=== {'both GPUs at once' if both else 'GPU 0 alone'} ===")
        print("| bytes | mode | blocks x threads x unroll | us | GB/s per direction |")
        print("|---|---|---|---|---|")
        for nbytes, mode, b, th, u, t in rows:
            m = ["write", "read", "write+read"][mode]
            print(f"| {nbytes} | {m} | {b}x{th}x{u} | {t:.2f} | {nbytes / t / 1e3:.2f} |")
        for nbytes, a, b in ce:
            print(f"| {nbytes} | CE D2H / H2D | | {a:.2f} / {b:.2f} | {nbytes / a / 1e3:.2f} / {nbytes / b / 1e3:.2f} |")
        sys.stdout.flush()
    dist.barrier()


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "both"
    if which in ("one", "all"):
        mp.spawn(worker, args=(1, False), nprocs=1, join=True)
    if which in ("both", "all"):
        mp.spawn(worker, args=(2, True), nprocs=2, join=True)
