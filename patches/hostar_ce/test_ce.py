"""Bit-exactness + latency test for /hostar/cear.py (copy-engine all-reduce) on 2x RTX 3090, no P2P.

Two processes, one NCCL process group, GPUs 0 and 1:
  * torch.equal vs NCCL for 0.5, 2, 4.5, 8, 16, 32 MB and piece counts 2..16, plus a 60-call
    stress loop of interleaved sizes and piece counts back to back (slot/parity race hunt);
  * the CUDA-graph guard: eligible() must be False while a stream is capturing;
  * timing per size and piece count against torch.distributed (NCCL) and the CPU enqueue cost;
  * the cuda_communicator glue: the dispatch helper (stub test) and, in the worker, the real
    _init_ce_collective() + dispatch + all_reduce path with a gloo cpu group and /dev/shm unlink.

Run (does not start vLLM):

  docker run --rm --gpus '"device=0,1"' --ipc=host --shm-size 4g -e NCCL_P2P_DISABLE=1 \
    -e NCCL_CUMEM_ENABLE=0 -e HOSTAR_BUILD_DIR=/b -v ~/.cache/qwen4-w4a16/hostar-bench:/b \
    -v /home/eren/ai/qwen4-35b-3090/patches/hostar_ce:/hostar:ro --entrypoint python3 \
    vllm/vllm-openai@sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286 \
    /hostar/test_ce.py
"""
import os
import random
import sys
import time

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cear import CopyEngineAllReduce, create_shm  # noqa: E402

CAP = int(os.environ.get("VLLM_CE_ALLREDUCE_MAX_BYTES", str(33 << 20)))
SIZES_MB = (0.5, 2, 4.5, 8, 16, 32)
PIECES = (2, 3, 4, 6, 8, 10, 12, 16)
ITERS = 20


def timeit(fn, iters=ITERS):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    a, b = torch.cuda.Event(True), torch.cuda.Event(True)
    a.record()
    for _ in range(iters):
        fn()
    b.record()
    b.synchronize()
    return a.elapsed_time(b) * 1e3 / iters


def cpu_us(fn, iters=100):
    """Host time to enqueue one call (no sync), us: is the launcher keeping up with the GPU?"""
    fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    dt = (time.perf_counter() - t0) * 1e6 / iters
    torch.cuda.synchronize()
    return dt


def mb_tensor(mb, dev, rank, seed=0):
    n = int(mb * (1 << 20)) // 2
    g = torch.Generator(device=dev).manual_seed(seed * 7919 + rank)
    return torch.randn(n, dtype=torch.bfloat16, device=dev, generator=g)


def both_rank_check(ok, dev):
    """A rank-local pass must be a pass on both ranks."""
    t = torch.tensor([1 if ok else 0], dtype=torch.int32, device=dev)
    dist.all_reduce(t, op=dist.ReduceOp.MIN)
    return int(t.item()) == 1


def worker(rank):
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29571")
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=2, device_id=torch.device("cuda", rank))
    dev = torch.device("cuda", rank)
    name = "cear_test"
    if rank == 0:
        create_shm(name, CAP)
    dist.barrier()
    ce = CopyEngineAllReduce(name, rank, CAP, dev, pieces=10)
    dist.barrier()
    if rank == 0:
        os.unlink(f"/dev/shm/{name}")
    say = (lambda *a: print(*a, flush=True)) if rank == 0 else (lambda *a: None)

    # -- 1. bit-exactness per size and piece count ------------------------------------------
    bad = 0
    for mb in SIZES_MB:
        x = mb_tensor(mb, dev, rank, seed=1)
        x0 = x.clone()
        ref = x.clone()
        dist.all_reduce(ref)
        res = []
        for p in PIECES:
            ce.pieces = p
            y = ce.all_reduce(x)
            ok = torch.equal(y, ref) and torch.equal(x, x0)
            bad += 0 if ok else 1
            res.append(f"p{p}:{'ok' if ok else 'MISMATCH'}")
        if not both_rank_check(bad == 0, dev):
            say(f"{mb:5.1f} MB  " + " ".join(res) + "   <-- FAIL")
            bad += 1
        else:
            say(f"{mb:5.1f} MB  " + " ".join(res))

    # -- 2. out= path and a 60-call interleaved stress (same sequence on both ranks) ---------
    x = mb_tensor(2, dev, rank, seed=2)
    ref = x.clone()
    dist.all_reduce(ref)
    out = torch.empty_like(x)
    ce.pieces = 10
    ok = torch.equal(ce.all_reduce(x, out=out), ref) and torch.equal(out, ref)
    bad += 0 if both_rank_check(ok, dev) else 1
    say(f"out= path            {'ok' if ok else 'MISMATCH'}")

    cases = [(1100, 2048), (1, 2048), (7, 2048), (4097, 1), (2048, 2048), (12, 2048), (3, 2048),
             (513, 2048)]
    shape_rng = random.Random(1234)  # same sequence on both ranks
    fails = 0
    for i in range(60):
        rows, cols = cases[shape_rng.randrange(len(cases))]
        p = shape_rng.choice(PIECES)
        g = torch.Generator(device=dev).manual_seed(10000 + 17 * i + rank)
        x = torch.randn(rows, cols, dtype=torch.bfloat16, device=dev, generator=g)
        ref = x.clone()
        dist.all_reduce(ref)
        ce.pieces = p
        y = ce.all_reduce(x)
        if not torch.equal(y, ref):
            fails += 1
            say(f"stress {i}: {rows}x{cols} p{p} MISMATCH")
    if not both_rank_check(fails == 0, dev):
        bad += 1
    say(f"stress 60 interleaved sizes/pieces  {'ok' if fails == 0 else f'{fails} MISMATCH'}")

    # -- 3. glue: the overlay's own init + dispatch + all_reduce ------------------------------
    from vllm.distributed.device_communicators.cuda_communicator import (
        _host_ar_dispatch,
        _init_ce_collective,
    )

    gloo = dist.new_group(backend="gloo")
    ce2 = _init_ce_collective(gloo, [0, 1], rank, dev, CAP, 10, 256 << 10)
    ok = ce2 is not None
    if ok:
        x = mb_tensor(4.5, dev, rank, seed=8)
        ref = x.clone()
        dist.all_reduce(ref)
        backend = _host_ar_dispatch(None, ce2, x)
        ok = backend is ce2 and torch.equal(backend.all_reduce(x), ref)
    bad += 0 if both_rank_check(ok, dev) else 1
    say(f"_init_ce_collective + dispatch + all_reduce (gloo group)  {'ok' if ok else 'FAIL'}")

    # -- 4. CUDA-graph guard ----------------------------------------------------------------
    x = mb_tensor(0.5, dev, rank, seed=3)
    side = torch.cuda.Stream()
    with torch.cuda.stream(side):
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            x.zero_()  # a real op, so capture is not empty
            captured = torch.cuda.is_current_stream_capturing()
            elig = ce.eligible(x)
    ok = bool(captured) and not elig and ce.eligible(x)
    bad += 0 if both_rank_check(ok, dev) else 1
    say(f"eligible() inside capture False, outside True  {'ok' if ok else 'FAIL'}")
    say(f"exactness: {'PASS' if bad == 0 else f'{bad} FAILURES'}")

    # -- 5. timing vs NCCL ------------------------------------------------------------------
    ce.pieces = 10
    if rank == 0:
        say("\n  size |         NCCL | " + " | ".join(f"ceAR p{p:<2}" for p in PIECES)
            + " |  gain | pieces used")
    for mb in SIZES_MB:
        x = mb_tensor(mb, dev, rank, seed=4)
        ce.pieces = 10  # the overlay default this test recommends
        used = ce.pieces_for(x.numel() * x.element_size())
        t_nccl = timeit(lambda: dist.all_reduce(x.clone()))
        ts = []
        for p in PIECES:
            ce.pieces = p
            ce.all_reduce(x)  # warm
            ts.append(timeit(lambda: ce.all_reduce(x)))
        if rank == 0:
            gain = 100 * (1 - min(ts) / t_nccl)
            say(f"{mb:5.1f} MB | {t_nccl:9.1f}us | "
                + " | ".join(f"{t:7.1f}us" for t in ts)
                + f" | {gain:4.0f}% | {used}")

    # Host-side cost of one call: back-to-back (may be paced by a full launch queue) and cold
    # (empty queue after a sync = pure enqueue cost), against NCCL's own enqueue cost.
    x = mb_tensor(4.5, dev, rank, seed=7)
    ce.pieces = 10
    t_gpu = timeit(lambda: ce.all_reduce(x), 40)
    t_cpu = cpu_us(lambda: ce.all_reduce(x))
    t_nccl_cpu = cpu_us(lambda: dist.all_reduce(x.clone()))
    cold = []
    for _ in range(10):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        ce.all_reduce(x)
        cold.append((time.perf_counter() - t0) * 1e6)
    torch.cuda.synchronize()
    if rank == 0:
        say(f"\n4.5 MB p10: gpu {t_gpu:.1f}us/call; host enqueue back-to-back {t_cpu:.1f}us, "
            f"cold {min(cold):.1f}us; NCCL host enqueue {t_nccl_cpu:.1f}us")

    dist.barrier()
    os._exit(0)


def dispatch_unit_test():
    """The glue in cuda_communicator.py: hostar for small tensors, ceAR above its cap, else NCCL."""
    from vllm.distributed.device_communicators.cuda_communicator import (
        _host_ar_dispatch as dispatch,
    )

    class Stub:
        def __init__(self, name, ok):
            self.name, self.ok, self.used = name, ok, 0

        def eligible(self, x):
            return self.ok

        def all_reduce(self, x):
            self.used += 1
            return self.name

    small, large = Stub("hostar", True), Stub("cear", True)
    assert dispatch(small, large, object()) is small, "hostar must win when both are eligible"
    assert dispatch(None, large, object()) is large, "ceAR takes over without hostar"
    assert dispatch(Stub("hostar", False), large, object()) is large
    assert dispatch(small, Stub("cear", False), object()) is small
    assert dispatch(None, None, object()) is None, "no host backend -> NCCL"
    print("dispatch unit test  PASS (hostar first, ceAR second, None -> NCCL)")


if __name__ == "__main__":
    if "--dispatch" in sys.argv:
        dispatch_unit_test()
        sys.exit(0)
    if "--kernels-only" not in sys.argv:
        dispatch_unit_test()  # fails loudly if the patched file is not mounted; kernels don't need it
    mp.spawn(worker, nprocs=2)
