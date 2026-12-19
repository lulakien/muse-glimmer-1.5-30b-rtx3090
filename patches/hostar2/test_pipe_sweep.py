"""[hostar2] all-reduce sweep at Muse Glimmer's decode widths (hidden 6656, fp16): raw hostar (blocks x threads) vs the
pipelined kernel (blocks, writer/reader threads, sub-chunk size, loads in flight), plus bit-exactness vs NCCL and
vs the raw path, an aliasing (out = inp) check, and a mixed-size / mixed-path stress graph.

Timing, per config and size, both inside CUDA graphs:
  single  : graph with one all-reduce, median of event pairs per replay (includes the graph launch);
  inter   : graph with 16 x (busy GEMM + all-reduce) minus a graph with the 16 busy GEMMs alone, / 16 -- closer to the
            server, where every all-reduce sits between two GEMMs.

Run (does not start vLLM; take /tmp/qwen4-gpu.lock):
  flock /tmp/qwen4-gpu.lock docker run --rm --gpus '"device=0,1"' --ipc=host --shm-size 2g -e NCCL_P2P_DISABLE=1 \
    -e HOSTAR_BUILD_DIR=/build -v $HOME/.cache/muse-glimmer/hostar2-test-build:/build \
    -v $PWD/patches/hostar2:/hostar --entrypoint python3 $IMAGE /hostar/test_pipe_sweep.py [quick]
"""
import itertools
import os
import sys
import uuid

os.environ.setdefault("HOSTAR_LL_MAX_BYTES", "16384")
os.environ.setdefault("HOSTAR_LL_BLOCKS", "8")
os.environ.setdefault("HOSTAR_LL_THREADS", "128")
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hostar as H  # noqa: E402

W = 6656
QUICK = len(sys.argv) > 1 and sys.argv[1] == "quick"
ROWS = [1, 8, 11, 16] if QUICK else [1, 2, 4, 8, 11, 16]
RAW_CFGS = [(4, 256)] if QUICK else [(4, 256), (4, 1024)]
# (version, blocks, wthreads, threads, sub_bytes, unroll); version 1/2 (+10: acq_rel fences)
PIPE_CFGS = (
    [(12, 4, 128, 416, 8192, 2), (2, 4, 128, 416, 8192, 2)] if QUICK else
    [(v, b, w, w + (32 if v % 10 == 2 else 0) + r, sub, 2)
     for v in (1, 11, 2, 12) for b in (4, 8) for (w, r) in ((128, 256), (256, 256))
     for sub in (4096, 8192, 16384, 32768)]
    + [(v, b, 32, th, 0, u) for v in (3, 13) for b in (4, 8, 16) for th in (256, 512) for u in (2, 4)])
ITERS = 300


def median_us(fn, iters=ITERS):
    ev0 = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ev1 = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for i in range(iters):
        ev0[i].record(); fn(); ev1[i].record()
    torch.cuda.synchronize()
    t = sorted(ev0[i].elapsed_time(ev1[i]) * 1e3 for i in range(iters))
    return t[len(t) // 2]


_KEEP = []


def fresh(rank, dev, cap):
    names = [f"har2_{uuid.uuid4().hex[:12]}" if rank == 0 else None]
    dist.broadcast_object_list(names, src=0)
    if rank == 0:
        H.create_shm(names[0], cap)
    dist.barrier()
    ar = H.HostAllReduce(names[0], rank, cap, dev, blocks=4)
    _KEEP.append(ar)
    dist.barrier()
    if rank == 0:
        os.unlink(f"/dev/shm/{names[0]}")
    return ar


def set_path(ar, path, cfg):
    if path == "raw":
        ar.pipe_min = 1 << 62
        ar.blocks, ar.threads = cfg
    else:
        ar.pipe_min = 0
        (ar.pipe_version, ar.pipe_blocks, ar.pipe_wthreads, ar.pipe_threads, ar.pipe_sub,
         ar.pipe_unroll) = cfg


def run(rank, world, port):
    os.environ["MASTER_ADDR"] = "127.0.0.1"; os.environ["MASTER_PORT"] = str(port)
    torch.cuda.set_device(rank)
    dev = torch.device(f"cuda:{rank}")
    dist.init_process_group("nccl", rank=rank, world_size=world)
    cap = 256 << 10
    gen = torch.Generator(device="cpu").manual_seed(1234 + rank)
    xs = {r: (torch.randn((r, W), generator=gen) * 4).to(torch.float16).to(dev) for r in ROWS}
    refs = {}
    for r, x in xs.items():
        y = x.clone(); dist.all_reduce(y); refs[r] = y
    busy_a = torch.randn((8, 6656), device=dev, dtype=torch.float16)
    busy_b = torch.randn((6656, 2304), device=dev, dtype=torch.float16)
    torch.mm(busy_a, busy_b); torch.cuda.synchronize()  # cuBLAS handle before any capture
    ar = fresh(rank, dev, cap)
    fails = []
    results = {}  # (path, cfg) -> {rows: (single, inter)}

    def busy_graph():
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            for _ in range(16):
                torch.mm(busy_a, busy_b)
        return g

    gb = busy_graph(); gb.replay(); torch.cuda.synchronize()
    t_busy = median_us(gb.replay, 100)

    def bench(path, cfg):
        set_path(ar, path, cfg)
        row = {}
        for r, x in xs.items():
            o = torch.empty_like(x)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                ar.all_reduce(x, out=o)
            g.replay(); torch.cuda.synchronize()
            ok = torch.equal(o, refs[r])
            t1 = median_us(g.replay)
            ok = ok and torch.equal(o, refs[r])
            outs = [torch.empty_like(x) for _ in range(16)]
            g2 = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g2):
                for k in range(16):
                    torch.mm(busy_a, busy_b)
                    ar.all_reduce(x, out=outs[k])
            g2.replay(); torch.cuda.synchronize()
            t2 = (median_us(g2.replay, 100) - t_busy) / 16
            ok = ok and all(torch.equal(oo, refs[r]) for oo in outs)
            if not ok:
                fails.append(f"{path} {cfg} rows={r}")
            row[r] = (t1, t2)
        dist.barrier()
        results[(path, cfg)] = row

    for cfg in RAW_CFGS:
        bench("raw", cfg)
    for cfg in PIPE_CFGS:
        bench("pipe", cfg)

    # aliasing: out = inp, pipelined path
    set_path(ar, "pipe", PIPE_CFGS[0])
    for r in ROWS:
        y = xs[r].clone()
        ar.all_reduce(y, out=y); torch.cuda.synchronize()
        if not torch.equal(y, refs[r]):
            fails.append(f"alias rows={r}")
    # odd sizes (any multiple of 16 bytes) on the pipelined path, vs NCCL, eager
    for n in (8, 24, 1000, 6656 * 3 + 8, 100000):
        x = torch.randn(n, generator=gen).to(torch.float16).to(dev)
        y = x.clone(); dist.all_reduce(y)
        o = ar.all_reduce(x)
        torch.cuda.synchronize()
        if not torch.equal(o, y):
            fails.append(f"odd n={n}")
    # bf16 / fp32 on the pipelined path
    for dt in (torch.bfloat16, torch.float32):
        x = torch.randn((8, W), generator=gen).to(dt).to(dev)
        y = x.clone(); dist.all_reduce(y)
        o = ar.all_reduce(x); torch.cuda.synchronize()
        if not torch.equal(o, y):
            fails.append(f"dtype {dt}")
    # stress: LL, raw and pipelined calls of mixed sizes in one graph, many replays
    ar.pipe_min = 32768
    (ar.pipe_version, ar.pipe_blocks, ar.pipe_wthreads, ar.pipe_threads, ar.pipe_sub,
     ar.pipe_unroll) = PIPE_CFGS[-1]
    small = (torch.randn((1, W), generator=gen) * 4).to(torch.float16).to(dev)  # 13 KB: LL
    mid = (torch.randn((2, W), generator=gen) * 4).to(torch.float16).to(dev)  # 26 KB: raw
    rs = small.clone(); dist.all_reduce(rs); rm = mid.clone(); dist.all_reduce(rm)
    seqs = [small, xs[8], mid, xs[16], xs[11], small, small, mid, xs[8], xs[8], mid, xs[1]]
    refmap = {id(small): rs, id(mid): rm}
    for r, x in xs.items():
        refmap[id(x)] = refs[r]
    outs = []
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for x in seqs:
            o = torch.empty_like(x); ar.all_reduce(x, out=o); outs.append((x, o))
    for _ in range(3000):
        g.replay()
    torch.cuda.synchronize()
    if not all(torch.equal(o, refmap[id(x)]) for x, o in outs):
        fails.append("stress")

    if rank == 0:
        print(f"busy graph (16 GEMMs 8x6656x2304): {t_busy:.1f} us")
        hdr = "| path | cfg | " + " | ".join(f"{r}x{W} ({r * W * 2 // 1024} KB)" for r in ROWS) + " |"
        print("single-call graph, median us (includes graph launch):")
        print(hdr); print("|---" * (len(ROWS) + 2) + "|")
        for (path, cfg), row in results.items():
            print(f"| {path} | {cfg} | " + " | ".join(f"{row[r][0]:.2f}" for r in ROWS) + " |")
        print("\nbetween GEMMs (16 x (GEMM + AR) - 16 x GEMM) / 16, us:")
        print(hdr); print("|---" * (len(ROWS) + 2) + "|")
        for (path, cfg), row in results.items():
            print(f"| {path} | {cfg} | " + " | ".join(f"{row[r][1]:.2f}" for r in ROWS) + " |")
        # best per size
        print("\nbest 'between GEMMs' per size:")
        for r in ROWS:
            best = sorted(results.items(), key=lambda kv: kv[1][r][1])[:5]
            print(f"  rows={r}: " + "; ".join(f"{p} {c} {row[r][1]:.2f}" for (p, c), row in best))
        print("FAILURES:", fails or "none", flush=True)
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    mp.spawn(run, args=(2, 29561), nprocs=2, join=True)
