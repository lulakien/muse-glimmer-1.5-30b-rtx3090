"""[hostll] LL path sweep: CTA count x threads for 4-64 KB bf16 all-reduces, bit-exactness vs NCCL, and a
mixed-size stress run (LL calls of different sizes back to back, with odd numbers of raw calls in between),
which is the pattern that could hang when the LL and raw paths shared per-CTA sequence counters.

Run (does not start vLLM; take /tmp/qwen4-gpu.lock):

  docker run --rm --gpus '"device=0,1"' --ipc=host --shm-size 2g -e NCCL_P2P_DISABLE=1 \
    -v /home/eren/ai/qwen4-35b-3090/patches/hostll:/hostar --entrypoint python3 \
    vllm/vllm-openai@sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286 \
    /hostar/test_ll_sweep.py
"""
import os
import sys
import uuid

os.environ.setdefault("HOSTAR_LL_MAX_BYTES", "65536")
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hostar as H  # noqa: E402

SIZES = [(1, 2048), (3, 2048), (4, 2048), (8, 2048), (12, 2048), (16, 2048)]
CFGS = [(8, 128), (8, 256), (16, 128), (16, 256), (32, 64), (32, 128), (64, 64)]
ITERS = 500
RAW_CFGS = [(4, 256), (8, 256), (8, 128), (16, 128), (16, 256), (32, 128)]


def median_us(fn, iters=ITERS):
    ev0 = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ev1 = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for i in range(iters):
        ev0[i].record(); fn(); ev1[i].record()
    torch.cuda.synchronize()
    t = sorted(ev0[i].elapsed_time(ev1[i]) * 1e3 for i in range(iters))
    return t[len(t) // 2]


_KEEP = []  # never free a registered mapping (a reused VA would still be cudaHostRegister'ed)


def fresh(rank, dev, cap, blocks):
    names = [f"hll_{uuid.uuid4().hex[:12]}" if rank == 0 else None]
    dist.broadcast_object_list(names, src=0)
    if rank == 0:
        H.create_shm(names[0], cap)
    dist.barrier()
    ar = H.HostAllReduce(names[0], rank, cap, dev, blocks=4)
    ar.ll_blocks = blocks
    _KEEP.append(ar)
    dist.barrier()
    if rank == 0:
        os.unlink(f"/dev/shm/{names[0]}")
    return ar


def run(rank, world, port):
    os.environ["MASTER_ADDR"] = "127.0.0.1"; os.environ["MASTER_PORT"] = str(port)
    torch.cuda.set_device(rank)
    dev = torch.device(f"cuda:{rank}")
    dist.init_process_group("nccl", rank=rank, world_size=world)
    cap = 256 << 10
    gen = torch.Generator(device="cpu").manual_seed(99 + rank)
    xs = {s: torch.randn(s, generator=gen).to(torch.bfloat16).to(dev) for s in SIZES}
    refs = {}
    for s, x in xs.items():
        r = x.clone(); dist.all_reduce(r); refs[s] = r
    rows, fails = [], []
    # raw path baseline per size
    base = {}
    for rb, rt in RAW_CFGS:
        ar = fresh(rank, dev, cap, 8)
        ar.blocks, ar.threads = rb, rt
        for s, x in xs.items():
            ar.ll_max = 0
            o = torch.empty_like(x); g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                ar.all_reduce(x, out=o)
            g.replay(); torch.cuda.synchronize()
            if not torch.equal(o, refs[s]): fails.append(f"raw {rb}x{rt} {s}")
            base[(rb, rt, s)] = median_us(g.replay)
        dist.barrier()
    for blocks, threads in CFGS:
        H.LL_THREADS = threads
        ar = fresh(rank, dev, cap, blocks)
        row = []
        for s, x in xs.items():
            o = torch.empty_like(x); g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                ar.all_reduce(x, out=o)
            g.replay(); torch.cuda.synchronize()
            ok = torch.equal(o, refs[s])
            t = median_us(g.replay)
            ok = ok and torch.equal(o, refs[s])
            if not ok: fails.append(f"LL {blocks}x{threads} {s}")
            row.append(t)
        rows.append(((blocks, threads), row))
        dist.barrier()
    # stress: mixed LL sizes back to back plus odd raw counts, one graph, many replays
    H.LL_THREADS = int(os.environ.get("STRESS_THREADS", "128"))
    ar = fresh(rank, dev, cap, int(os.environ.get("STRESS_BLOCKS", "16")))
    big = torch.randn((32, 2048), generator=gen).to(torch.bfloat16).to(dev)
    rbig = big.clone(); dist.all_reduce(rbig)
    seq = [(1, 2048), (16, 2048), "raw", (3, 2048), (8, 2048), (1, 2048), (12, 2048), "raw", "raw", (4, 2048)]
    outs = []
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for item in seq:
            if item == "raw":
                o = torch.empty_like(big); ar.all_reduce(big, out=o); outs.append(("raw", o))
            else:
                o = torch.empty_like(xs[item]); ar.all_reduce(xs[item], out=o); outs.append((item, o))
    for _ in range(2000):
        g.replay()
    torch.cuda.synchronize()
    ok = all(torch.equal(o, rbig if k == "raw" else refs[k]) for k, o in outs)
    if not ok: fails.append("stress")
    if rank == 0:
        hdr = "| blocks x threads | " + " | ".join(f"{s[0]}x2048 ({s[0]*4} KB)" for s in SIZES) + " |"
        print(hdr); print("|---" * (len(SIZES) + 1) + "|")
        for rb, rt in RAW_CFGS:
            print(f"| raw {rb}x{rt} | " + " | ".join(f"{base[(rb, rt, s)]:.2f}" for s in SIZES) + " |")
        for (b, t), row in rows:
            print(f"| LL {b}x{t} | " + " | ".join(f"{v:.2f}" for v in row) + " |")
        print(f"stress (2000 replays x {len(seq)} mixed calls): {'PASS' if 'stress' not in fails else 'FAIL'}")
        print("FAILURES:", fails or "none", flush=True)
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    mp.spawn(run, args=(2, 29541), nprocs=2, join=True)
