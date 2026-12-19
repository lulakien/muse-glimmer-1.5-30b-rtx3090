"""hostpf: all-reduce bit-exactness and latency with / without the L2-prefetch role (2 ranks, CUDA graphs)."""
import os, sys, uuid
os.environ.setdefault("HOSTAR_LL_MAX_BYTES", "16384"); os.environ.setdefault("HOSTAR_PF_BLOCKS", "32")
import torch, torch.distributed as dist, torch.multiprocessing as mp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("HOSTAR_BUILD_DIR", "/tmp/hostpf_build")
import hostar as H

def med(fn, it=400):
    e0 = [torch.cuda.Event(True) for _ in range(it)]; e1 = [torch.cuda.Event(True) for _ in range(it)]
    for i in range(it): e0[i].record(); fn(); e1[i].record()
    torch.cuda.synchronize(); t = sorted(a.elapsed_time(b) * 1e3 for a, b in zip(e0, e1)); return t[len(t) // 2]

def run(rank, world, port):
    os.environ["MASTER_ADDR"] = "127.0.0.1"; os.environ["MASTER_PORT"] = str(port)
    torch.cuda.set_device(rank); dev = torch.device(f"cuda:{rank}")
    dist.init_process_group("nccl", rank=rank, world_size=world)
    names = [f"hpf_{uuid.uuid4().hex[:10]}" if rank == 0 else None]; dist.broadcast_object_list(names, src=0)
    if rank == 0: H.create_shm(names[0], 256 << 10)
    dist.barrier(); ar = H.HostAllReduce(names[0], rank, 256 << 10, dev, blocks=4); ar.ll_blocks = 8
    dist.barrier()
    if rank == 0: os.unlink(f"/dev/shm/{names[0]}")
    wd = torch.randint(-127, 127, (272, 8192), dtype=torch.int8, device=dev)
    wu = torch.randint(-127, 127, (8192, 256), dtype=torch.int8, device=dev)
    gen = torch.Generator(device="cpu").manual_seed(7 + rank)
    rows = []; ok_all = True
    for m in (1, 3, 8, 16):
        x = torch.randn((m, 2048), generator=gen).to(torch.bfloat16).to(dev); ref = x.clone(); dist.all_reduce(ref)
        res = []
        for pf in (False, True):
            o = torch.empty_like(x); g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                if pf: H.set_prefetch(wd, wu)
                ar.all_reduce(x, out=o)
            g.replay(); torch.cuda.synchronize(); ok = torch.equal(o, ref)
            t = med(g.replay); ok = ok and torch.equal(o, ref); ok_all &= ok
            res.append((t, ok))
        rows.append((m, res))
    if rank == 0:
        for m, res in rows:
            print(f"M={m:2d} ({m*4} KB): plain {res[0][0]:.2f} us ok={res[0][1]} | +prefetch 4.3 MB {res[1][0]:.2f} us ok={res[1][1]}")
        print("ALL OK" if ok_all else "FAIL", flush=True)
    os._exit(0)

if __name__ == "__main__":
    mp.spawn(run, args=(2, 29551), nprocs=2, join=True)
