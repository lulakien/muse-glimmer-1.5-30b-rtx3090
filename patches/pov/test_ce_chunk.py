"""[pov-chunk] test: ceAR all-reduces above the cap (consecutive cap-sized calls) vs NCCL, on 2x RTX 3090 (no P2P).

  * torch.equal vs NCCL (dist.all_reduce) for fp16 / bf16 / fp32 tensors just above, at 2x and at 4x the cap,
    odd element counts and prefill shapes (8192 x 6656 rows: the embedding all-reduce at MNBT 8192), x unchanged;
  * interleaved with pov's async start/finish_parts calls (2*k parts in flight, same order on both ranks) so the
    chunked calls share the slot ring with them;
  * eligible() / fits() bounds and the CUDA-graph guard;
  * timing of the 8192 x 6656 fp16 all-reduce: chunked ceAR vs NCCL.

  docker run --rm --gpus '"device=0,1"' --ipc=host --shm-size 4g -e NCCL_P2P_DISABLE=1 -e NCCL_CUMEM_ENABLE=0 \
    -e MUSE_POV_SPLITS=3 -v $PWD/patches/pov:/pov:ro --entrypoint python3 $IMAGE /pov/test_ce_chunk.py
"""
import os
import sys

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cear  # noqa: E402
from cear import CopyEngineAllReduce, create_shm  # noqa: E402

CAP = int(os.environ.get("VLLM_CE_ALLREDUCE_MAX_BYTES", str(64 << 20)))


def worker(rank):
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29573")
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=2, device_id=torch.device("cuda", rank))
    dev = torch.device("cuda", rank)
    name = "cear_chunk_test"
    if rank == 0:
        create_shm(name, CAP)
    dist.barrier()
    ce = CopyEngineAllReduce(name, rank, CAP, dev, pieces=10, min_bytes=256 << 10)
    dist.barrier()
    if rank == 0:
        os.unlink(f"/dev/shm/{name}")
    say = (lambda *a: print(*a, flush=True)) if rank == 0 else (lambda *a: None)
    bad = 0

    def check(ok):
        t = torch.tensor([1 if ok else 0], dtype=torch.int32, device=dev)
        dist.all_reduce(t, op=dist.ReduceOp.MIN)
        return int(t.item()) == 1

    def rnd(shape, dtype, seed):
        g = torch.Generator(device=dev).manual_seed(seed * 7919 + rank)
        return torch.randn(shape, dtype=torch.float32, device=dev, generator=g).to(dtype)

    # -- 1. bit-exactness above the cap -------------------------------------------------------
    cases = []
    for dt in (torch.float16, torch.bfloat16, torch.float32):
        e = torch.tensor([], dtype=dt).element_size()
        cases += [((CAP // e + 8,), dt), ((2 * CAP // e,), dt), ((4 * CAP // e,), dt), ((3 * CAP // e // 2 + 5,), dt)]
    cases += [((8192, 6656), torch.float16), ((6144, 6656), torch.float16), ((8191, 6656), torch.bfloat16),
              ((5100, 6656), torch.float16), ((16384, 6656), torch.float16)]
    for i, (shape, dt) in enumerate(cases):
        x = rnd(shape, dt, 100 + i)
        x0, ref = x.clone(), x.clone()
        dist.all_reduce(ref)
        assert ce.eligible(x) and not ce.fits(x), (shape, dt)
        y = ce.all_reduce(x)
        ok = check(torch.equal(y, ref) and torch.equal(x, x0))
        bad += 0 if ok else 1
        say(f"{str(tuple(shape)):>16} {str(dt):>15} {x.numel() * x.element_size() / 2**20:7.1f} MiB  "
            f"{'ok' if ok else 'MISMATCH'}")
    out = torch.empty(8192, 6656, dtype=torch.float16, device=dev)
    x = rnd((8192, 6656), torch.float16, 7)
    ref = x.clone()
    dist.all_reduce(ref)
    ok = check(torch.equal(ce.all_reduce(x, out=out), ref) and torch.equal(out, ref))
    bad += 0 if ok else 1
    say(f"out= path above the cap  {'ok' if ok else 'MISMATCH'}")

    # -- 2. bounds and the CUDA-graph guard ------------------------------------------------------
    big = torch.empty(4 * CAP // 2 + 8, dtype=torch.float16, device=dev)
    one = torch.empty(CAP // 2, dtype=torch.float16, device=dev)
    ok = (not ce.eligible(big)) and ce.fits(one) and ce.eligible(one) == ce.fits(one)
    ok = ok if cear.CHUNKS == 4 else True
    s = torch.cuda.Stream(dev)
    g = torch.cuda.CUDAGraph()
    gx = torch.zeros(2 * CAP // 2, dtype=torch.float16, device=dev)
    with torch.cuda.stream(s):
        with torch.cuda.graph(g, stream=s):
            ok = ok and not ce.eligible(gx)
            gx.add_(1)
    ok = check(ok)
    bad += 0 if ok else 1
    say(f"eligible/fits bounds + capture guard  {'ok' if ok else 'FAIL'}")

    # -- 3. interleaved with pov's async parts (k=3: attn parts, then mlp parts, as muse_pov) ---------
    fails = 0
    k = int(os.environ.get("MUSE_POV_SPLITS", "3"))
    for it in range(12):
        n = (2048, 8192, 6144)[it % 3]
        rows = [n // k] * (k - 1) + [n - (k - 1) * (n // k)]
        parts = [rnd((r, 6656), torch.float16, 1000 + 31 * it + j) for j, r in enumerate(rows)]
        refs = [p.clone() for p in parts]
        for r in refs:
            dist.all_reduce(r)
        emb = rnd((n, 6656), torch.float16, 5000 + it)  # plain call before the layer (embedding)
        eref = emb.clone()
        dist.all_reduce(eref)
        e_out = ce.all_reduce(emb)
        hs = [ce.start(p) for p in parts]  # attn parts in flight
        mid = rnd((n, 6656), torch.float16, 7000 + it)  # a plain (possibly chunked) call while parts fly
        mref = mid.clone()
        dist.all_reduce(mref)
        m_out = ce.all_reduce(mid)
        got = []
        for h in hs:
            o, own = ce.finish_parts(h)
            got.append(o.float().add_(own.float()).to(o.dtype))
        good = torch.equal(e_out, eref) and torch.equal(m_out, mref)
        good = good and all(torch.equal(a, b) for a, b in zip(got, refs))
        fails += 0 if good else 1
    ok = check(fails == 0)
    bad += 0 if ok else 1
    say(f"interleaved with async parts (12 layers, n=2048/8192/6144)  {'ok' if ok else f'{fails} MISMATCH'}")

    # -- 4. timing: 8192 x 6656 fp16 (109 MB) -------------------------------------------------------
    x = rnd((8192, 6656), torch.float16, 9)

    def t(fn, iters=10):
        for _ in range(2):
            fn()
        torch.cuda.synchronize()
        dist.barrier()
        a, b = torch.cuda.Event(True), torch.cuda.Event(True)
        a.record()
        for _ in range(iters):
            fn()
        b.record()
        b.synchronize()
        return a.elapsed_time(b) / iters

    tn = t(lambda: dist.all_reduce(x.clone()))
    tc = t(lambda: ce.all_reduce(x))
    tclone = t(lambda: x.clone())
    say(f"8192x6656 fp16 all-reduce: NCCL {tn - tclone:.2f} ms, ceAR chunked {tc:.2f} ms")
    say("ALL OK" if bad == 0 else f"{bad} FAILURES")
    dist.destroy_process_group()


if __name__ == "__main__":
    mp.spawn(worker, nprocs=2)
