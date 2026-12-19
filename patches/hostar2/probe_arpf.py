"""[hostpf] Decode-layer replica on 2 GPUs: does an L2 prefetch of the next GEMM's weights, issued by extra CTAs of the
host all-reduce, shorten the step? Per rank, a CUDA graph runs 6 Muse Glimmer layers at M=8 fp16 with the served
per-rank shapes (humming W4A16, Meta-format uint4 gs256 fp zero point):
    qkv 2304x6656, gate 2048x6656 -> o_proj 6656x2048 -> AR -> gate_up 19968x6656 -> down 6656x9984 -> AR -> ...
(no attention/norms: they do not touch the weights). Variants: no prefetch; prefetch of the first X MB of the next
GEMM's weight (+ its scales) with N prefetch CTAs and a D ns delay. Bit-exactness of the all-reduce outputs is
checked against the no-prefetch graph.

  flock /tmp/qwen4-gpu.lock docker run --rm --gpus '"device=0,1"' --ipc=host --shm-size 2g -e NCCL_P2P_DISABLE=1 \
    -e HOSTAR_BUILD_DIR=/build -v $HOME/.cache/muse-glimmer/hostar2-test-build:/build \
    -v $PWD/patches/hostar2:/hostar --entrypoint python3 $IMAGE /hostar/probe_arpf.py
"""
import os
import sys
import uuid

os.environ.setdefault("HOSTAR_LL_MAX_BYTES", "16384")
os.environ.setdefault("HOSTAR_LL_BLOCKS", "8")
os.environ.setdefault("HOSTAR_LL_THREADS", "128")
os.environ.setdefault("HOSTAR_PF_BLOCKS", "16")
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hostar as H  # noqa: E402
from probe_l2pf import build  # noqa: E402

NL = 6
M = int(os.environ.get("PROBE_M", "8"))


def med(fn, it=60):
    e0 = [torch.cuda.Event(enable_timing=True) for _ in range(it)]
    e1 = [torch.cuda.Event(enable_timing=True) for _ in range(it)]
    for i in range(it):
        e0[i].record(); fn(); e1[i].record()
    torch.cuda.synchronize()
    t = sorted(a.elapsed_time(b) * 1e3 for a, b in zip(e0, e1))
    return t[it // 2]


def ranges(L, nbytes, with_scale):
    p = dict(L.named_parameters()) | dict(L.named_buffers())
    w = [t for n, t in p.items() if n.endswith("weight") and t.numel() > 1][0]
    ex = [t for n, t in p.items() if t.numel() > 1 and t.data_ptr() != w.data_ptr()]
    sc = max(ex, key=lambda t: t.numel()) if (ex and with_scale) else None
    wb = w.numel() * w.element_size()
    return (w.data_ptr(), min(wb, nbytes), sc.data_ptr() if sc is not None else 0,
            sc.numel() * sc.element_size() if sc is not None else 0)


def run(rank, world, port):
    os.environ["MASTER_ADDR"] = "127.0.0.1"; os.environ["MASTER_PORT"] = str(port)
    torch.cuda.set_device(rank)
    dev = torch.device(f"cuda:{rank}")
    dist.init_process_group("nccl", rank=rank, world_size=world)
    torch.manual_seed(100 + rank)
    names = [f"hpf2_{uuid.uuid4().hex[:10]}" if rank == 0 else None]
    dist.broadcast_object_list(names, src=0)
    if rank == 0:
        H.create_shm(names[0], 256 << 10)
    dist.barrier()
    ar = H.HostAllReduce(names[0], rank, 256 << 10, dev, blocks=4)
    dist.barrier()
    if rank == 0:
        os.unlink(f"/dev/shm/{names[0]}")
    layers = []
    for _ in range(NL):
        layers.append({k: build(n, kk) for k, (n, kk) in
                       {"qkv": (2304, 6656), "gate": (2048, 6656), "o": (6656, 2048), "gu": (19968, 6656),
                        "down": (6656, 9984)}.items()})
    x = torch.randn(M, 6656, device=dev, dtype=torch.float16) * 0.1
    xa = torch.randn(M, 2048, device=dev, dtype=torch.float16) * 0.1
    xm = torch.randn(M, 9984, device=dev, dtype=torch.float16) * 0.1
    torch.cuda.synchronize()

    def body(pf):  # pf: None or (nbytes, with_scale)
        outs = []
        for i, Ls in enumerate(layers):
            Ls["qkv"](x); Ls["gate"](x)
            o = Ls["o"](xa)
            if pf:
                H.set_prefetch_raw(*ranges(Ls["gu"], *pf))
            outs.append(ar.all_reduce(o))
            Ls["gu"](outs[-1])
            d = Ls["down"](xm)
            if pf and i + 1 < NL:
                H.set_prefetch_raw(*ranges(layers[i + 1]["qkv"], *pf))
            outs.append(ar.all_reduce(d))
        return outs

    def graph(pf):
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            outs = body(pf)
        g.replay(); torch.cuda.synchronize()
        return g, outs

    body(None); torch.cuda.synchronize()  # JIT / autotune outside capture
    g0, ref = graph(None)
    res = []
    fails = []
    MB = 1 << 20
    variants = [(None, 0, 0)]
    for nbytes in (2 * MB, 4 * MB, 5 * MB):
        for blocks in (16, 32):
            for delay in (0, 1500, 4000, 10000):
                variants.append(((nbytes, True), blocks, delay))
    variants += [((4 * MB, False), 16, 1500), ((8 * MB, True), 32, 1500)]
    for pf, blocks, delay in variants:
        H.PF_BLOCKS = blocks if pf else 0
        H.ext().set_pf_delay(delay)
        dist.barrier()
        g, outs = graph(pf)
        t = [med(g.replay) for _ in range(3)]
        dist.barrier()
        t0 = [med(g0.replay) for _ in range(2)]
        if not all(torch.equal(a, b) for a, b in zip(outs, ref)):
            fails.append(str((pf, blocks, delay)))
        res.append((pf, blocks, delay, min(t), min(t0)))
    if rank == 0:
        print(f"{NL} layers, M={M}; per-variant: graph us (best of 3 medians) vs no-prefetch graph measured right after")
        for pf, blocks, delay, t, t0 in res:
            lab = "no prefetch" if pf is None else f"{pf[0] >> 20} MB{' +scale' if pf[1] else ''} {blocks} CTAs {delay} ns"
            print(f"  {lab:32s} {t:8.1f} us  (base {t0:8.1f}, d {t - t0:+7.1f} us = {(t - t0) / NL:+6.2f} us/layer)")
        print("FAILURES:", fails or "none", flush=True)
    os._exit(0)


if __name__ == "__main__":
    mp.spawn(run, args=(2, 29581), nprocs=2, join=True)
