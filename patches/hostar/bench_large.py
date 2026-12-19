"""hostar vs NCCL all-reduce at prefill sizes (0.5-32 MB) for several CTA counts; bit-exactness vs NCCL.
usage (in the vLLM image, 2 GPUs, --ipc=host): python3 /hostar/bench_large.py"""
import os
import sys

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
CAP = 33 << 20


def timeit(fn, iters):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    a, b = torch.cuda.Event(True), torch.cuda.Event(True)
    a.record()
    for _ in range(iters):
        fn()
    b.record()
    torch.cuda.synchronize()
    return a.elapsed_time(b) * 1e3 / iters


def worker(rank):
    os.environ["MASTER_ADDR"], os.environ["MASTER_PORT"] = "127.0.0.1", "29544"
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=2, device_id=torch.device("cuda", rank))
    from hostar import HostAllReduce, create_shm, ext
    ext()
    name = "hostar_bench_large"
    if rank == 0:
        create_shm(name, CAP)
    dist.barrier()
    dev = torch.device("cuda", rank)
    hars = {b: None for b in (8, 32, 82, 164, 256)}
    har = HostAllReduce(name, rank, CAP, dev, blocks=8)
    dist.barrier()
    if rank == 0:
        os.unlink(f"/dev/shm/{name}")
    for mb in (0.5, 2, 4.5, 8, 32):
        n = int(mb * (1 << 20)) // 2
        torch.manual_seed(rank)
        x = torch.randn(n, device=dev, dtype=torch.bfloat16)
        ref = x.clone()
        dist.all_reduce(ref)
        t_nccl = timeit(lambda: dist.all_reduce(x.clone()), 30)
        res = []
        for b in hars:
            har.blocks = b
            y = har.all_reduce(x)
            ok = torch.equal(y, ref)
            t = timeit(lambda: har.all_reduce(x), 30)
            res.append(f"b{b}:{t:7.1f}us{'' if ok else '!MISMATCH'}")
        if rank == 0:
            print(f"{mb:5.1f} MB nccl {t_nccl:7.1f}us | " + " ".join(res), flush=True)
    dist.barrier()
    os._exit(0)


if __name__ == "__main__":
    mp.spawn(worker, nprocs=2)
