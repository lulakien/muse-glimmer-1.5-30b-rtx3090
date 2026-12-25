"""[hostp7] Packed interleaved all-reduce vs the raw host path: exactness, soak and latency at Muse's decode sizes.

docker run --rm --gpus '"device=0,1"' --ipc=host --shm-size 2g -e NCCL_P2P_DISABLE=1 \
  -v $PWD/patches/hostp7:/hostar -v ~/.cache/muse-glimmer:/root/.cache -e HOSTAR_BUILD_DIR=/root/.cache/hostar-build \
  --entrypoint python3 IMAGE /hostar/test_p7.py [sweep|soak|caps]   (caps: add -e HOSTAR_EAGER_MAX_BYTES=1331200)   (MINUTES=8: every size wraps its 16-bit flag)
"""
import os
import sys
import time
import uuid

os.environ.setdefault("HOSTAR_LL_MAX_BYTES", "16384")
os.environ.setdefault("HOSTAR_LL_BLOCKS", "8")
os.environ.setdefault("HOSTAR_LL_THREADS", "128")
os.environ.setdefault("HOSTAR_P7_MAX_BYTES", "2097152")
os.environ.setdefault("HOSTAR_P7_ARENA_BYTES", str(1 << 30))
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hostar  # noqa: E402

ROWS = [int(r) for r in os.environ.get("ROWS", "4,5,8,11,16,20,32,44,64").split(",")]
W = 6656


def graph_of(fn, n):
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(n):
            fn()
    return g


def us(g, n, reps=60):
    g.replay(); torch.cuda.synchronize(); dist.barrier()
    ev = [torch.cuda.Event(enable_timing=True) for _ in range(reps + 1)]
    ev[0].record()
    for i in range(reps):
        g.replay(); ev[i + 1].record()
    torch.cuda.synchronize()
    t = sorted(ev[i].elapsed_time(ev[i + 1]) * 1e3 / n for i in range(reps))
    return t[len(t) // 2]


def run(rank, world, port, mode):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    torch.cuda.set_device(rank)
    dev = torch.device(f"cuda:{rank}")
    dist.init_process_group("nccl", rank=rank, world_size=world)
    name = [f"hostp7_{uuid.uuid4().hex[:10]}" if rank == 0 else None]
    dist.broadcast_object_list(name, src=0)
    if rank == 0:
        hostar.create_shm(name[0], 2 << 20)
        hostar.ext()  # one build
    dist.barrier()
    ar = hostar.HostAllReduce(name[0], rank, 2 << 20, dev, blocks=4)
    dist.barrier()
    if rank == 0:
        os.unlink(f"/dev/shm/{name[0]}")
    gen = torch.Generator().manual_seed(rank + 1)
    say = print if rank == 0 else (lambda *a, **k: None)

    if mode == "caps":  # HOSTAR_EAGER_MAX_BYTES: who takes a tensor, eager and while capturing; 104-128 rows exact in a graph
        lim = ar.eager_cap // (2 * W)
        for r in (8, lim, lim + 1, 104, 112, 120, 128):
            x = torch.randn((r, W), generator=gen).half().to(dev)
            ref = x.clone(); dist.all_reduce(ref)
            y, seen = torch.empty_like(x), []
            g = graph_of(lambda: (seen.append(ar.eligible(x)), ar.all_reduce(x, out=y)), 4)
            for _ in range(200):
                g.replay()
            assert ar.eligible(x) == (r <= lim) and all(seen) and torch.equal(y, ref), r
        say(f"caps ok: eager up to {lim} rows, graphs up to {ar.cap // (2 * W)}", flush=True)
    elif mode == "sweep":
        grids = [(4, 256, 1), (8, 128, 1), (8, 256, 1), (16, 128, 1), (16, 256, 1), (32, 128, 1), (32, 256, 1),
                 (64, 128, 1), (8, 256, 2), (16, 256, 2), (32, 128, 2)]
        say("us per call, back to back in one graph of 32\nrows   nccl    raw  | F=1: " + " ".join(f"{b}x{t}w{w}" for b, t, w in grids)
            + " | F=2 best", flush=True)
        for r in ROWS:
            x = torch.randn((r, W), generator=gen).half().to(dev)
            ref = x.clone(); dist.all_reduce(ref)
            y = torch.empty_like(x)
            gn = graph_of(lambda: dist.all_reduce(y), 32); y.zero_()
            tn = us(gn, 32)
            saved, ar.p7_max = ar.p7_max, 0
            traw = us(graph_of(lambda: ar.all_reduce(x, out=y), 32), 32)
            ar.p7_max = saved
            res = {}
            for F in (1, 2):
                for b, t, w in grids:
                    hostar.P7_FLAGS, hostar.P7_GRID = F, [(1 << 30, b, t, w)]
                    ar.p7.pop(r * W, None)
                    if len(ar.p7) == 0:
                        pass
                    # a fresh region and counters per config
                    k = (F, b, t, w)
                    n0 = len(ar.p7)
                    ar.p7[("pad", len(ar.p7))] = None
                    if len(ar.p7) >= hostar.P7_SIZES or ar._p7_region(r * W) is None:
                        ar.p7.clear(); ar.p7_next = (ar.ll_ptr + 8 * hostar.LL_MAX + 4095) // 4096 * 4096
                        torch.cuda.synchronize(); dist.barrier()
                        ar.p7_seq.zero_(); torch.cuda.synchronize()
                        import ctypes
                        if rank == 0:
                            ctypes.memset(ar.p7_next, 0, ar.p7_end - ar.p7_next)
                        dist.barrier()
                        assert ar._p7_region(r * W) is not None
                    g = graph_of(lambda: ar.all_reduce(x, out=y), 32)
                    res[k] = us(g, 32)
                    assert torch.equal(y, ref), (r, k)
            f1 = [res[(1, *g)] for g in grids]
            b2 = min((v, k) for k, v in res.items() if k[0] == 2)
            say(f"{r:4d} {tn:6.1f} {traw:6.1f}  | " + " ".join(f"{v:8.1f}" for v in f1) + f" | {b2[0]:.1f} {b2[1][1:]}", flush=True)
    else:  # soak: random sizes and inputs in random order, graphs and eager calls mixed, every result compared
        minutes = float(os.environ.get("MINUTES", "1"))
        sizes = [4, 5, 8, 10, 11, 12, 15, 16, 20, 24, 32, 44, 64, 128]
        case = {}
        for r in sizes:
            x = torch.randn((r, W), generator=gen).half().to(dev)
            ref = x.clone(); dist.all_reduce(ref)
            buf = torch.empty_like(x)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):  # chained: x -> sum -> (sum of equal halves) stays comparable
                ar.all_reduce(x, out=buf)
                bad = (buf != ref).sum()
                inpl = x.clone(); ar.all_reduce(inpl, out=inpl)
                bad = bad + (inpl != ref).sum()
            case[r] = (g, bad, x, ref)
        order = torch.Generator().manual_seed(7)
        total = torch.zeros((), dtype=torch.int64, device=dev)
        calls, end = 0, time.time() + 60 * minutes
        go = torch.ones(1, device=dev)
        while True:
            for i in torch.randint(0, len(sizes), (4000,), generator=order).tolist():
                g, bad, _, _ = case[sizes[i]]
                g.replay(); total += bad; calls += 2
            torch.cuda.synchronize()
            go.fill_(1.0 if time.time() < end else 0.0); dist.broadcast(go, 0)
            if go.item() == 0:
                break
        print(f"[rank{rank}] soak: {calls} calls, {int(total)} wrong elements, sizes on the packed path: "
              f"{sum(v is not None for v in ar.p7.values())}/{len(sizes)}", flush=True)
        assert int(total) == 0
    torch.cuda.synchronize(); dist.barrier()
    sys.stdout.flush()
    os._exit(0)  # tearing the process group down with captured NCCL graphs around can hang


if __name__ == "__main__":
    mp.spawn(run, args=(2, 29541, sys.argv[1] if len(sys.argv) > 1 else "sweep"), nprocs=2, join=True)
