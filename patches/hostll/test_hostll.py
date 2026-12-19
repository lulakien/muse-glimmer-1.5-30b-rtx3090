"""[hostll] LL all-reduce vs the raw hostar path vs NCCL: bit-exactness, graph replay, latency (2x RTX 3090).
Run like test_hostar.py with this directory mounted at /hostar.

Original docstring of test_hostar.py:

Two processes, one NCCL process group, GPUs 0 and 1:

  * all-reduce bit-exactness, bf16 [1..4, 2048] / [8, 2048] / [16, 2048] and fp32, outside and
    inside CUDA graph capture (3 replays per graph, one extra replay on the other double-buffer
    parity), against torch.distributed (NCCL);
  * all-gather bit-exactness for the per-step shapes this model needs (vocab-parallel logits
    shard [T, 124160] and the MTP fc_embedding/fc_hidden shard [T, 1024]), plus one over-cap
    shape that must fall back to NCCL;
  * median latency over 1000 iterations for both, same buffers, both inside a captured graph
    (that is how vLLM runs the decode step).

Run (does not start vLLM):

  docker run --rm --gpus '"device=0,1"' --ipc=host --shm-size 2g -e NCCL_P2P_DISABLE=1 \
    -v /home/eren/ai/qwen4-35b-3090/patches/hostar:/hostar --entrypoint python3 \
    vllm/vllm-openai@sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286 \
    /hostar/test_hostar.py
"""
import os
import sys
import uuid

os.environ.setdefault("HOSTAR_LL_MAX_BYTES", "65536")
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hostar import HostAllReduce, create_shm  # noqa: E402

ITERS = 1000
AR_CASES = [
    ("bf16 1x2048", (1, 2048), torch.bfloat16),
    ("bf16 2x2048", (2, 2048), torch.bfloat16),
    ("bf16 3x2048", (3, 2048), torch.bfloat16),
    ("bf16 4x2048", (4, 2048), torch.bfloat16),
    ("bf16 8x2048", (8, 2048), torch.bfloat16),
    ("bf16 16x2048", (16, 2048), torch.bfloat16),
    ("fp32 1x2048", (1, 2048), torch.float32),
    ("fp32 4x2048", (4, 2048), torch.float32),
]
# (label, per-rank shard shape, dtype) -- the gathered result is [2*rows, cols].
AG_CASES = [
    ("logits 1x124160", (1, 124160), torch.bfloat16),
    ("logits 2x124160", (2, 124160), torch.bfloat16),
    ("mtp fc 1x1024", (1, 1024), torch.bfloat16),
    ("over-cap 8x124160", (8, 124160), torch.bfloat16),
]
AG_CAP = int(os.environ.get("VLLM_HOST_ALLGATHER_MAX_BYTES", str(512 << 10)))


def median_us(fn, iters=ITERS):
    """Median us per call: one event pair per iteration, one sync at the end."""
    ev0 = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ev1 = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for i in range(iters):
        ev0[i].record()
        fn()
        ev1[i].record()
    torch.cuda.synchronize()
    times = sorted(ev0[i].elapsed_time(ev1[i]) * 1e3 for i in range(iters))
    return times[len(times) // 2]


def log(*a):
    print(*a, flush=True)


def run(rank, world_size, port):
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", str(port))
    torch.cuda.set_device(rank)
    dev = torch.device(f"cuda:{rank}")
    dist.init_process_group("nccl", rank=rank, world_size=world_size)
    torch.cuda.synchronize()

    cap = int(os.environ.get("VLLM_HOST_ALLREDUCE_MAX_BYTES", str(256 << 10)))
    # One shm file per collective, exactly as the patched communicator does (separate buffers,
    # separate flag blocks and counters).
    names = [f"hostar_test_{uuid.uuid4().hex[:12]}" if rank == 0 else None]
    dist.broadcast_object_list(names, src=0)
    if rank == 0:
        create_shm(names[0], cap)
        if AG_CAP > 0:
            create_shm(names[0] + "_ag", AG_CAP)
    dist.barrier()
    ar = HostAllReduce(names[0], rank, cap, dev, blocks=4)
    ag = (
        HostAllReduce(names[0] + "_ag", rank, AG_CAP, dev, blocks=4) if AG_CAP > 0 else None
    )
    dist.barrier()
    if rank == 0:
        os.unlink(f"/dev/shm/{names[0]}")
        if AG_CAP > 0:
            os.unlink(f"/dev/shm/{names[0]}_ag")
    log(f"[rank{rank}] hostar ready (ar cap {cap} B, ag cap {AG_CAP} B)")

    lines = []
    failures = []

    def check(label, ok, extra=""):
        lines.append(f"| {label} | {'PASS' if ok else 'FAIL'} {extra} |")
        if not ok:
            failures.append(label)

    # ---------------- all-reduce: bit-exactness ----------------
    gen = torch.Generator(device="cpu").manual_seed(1234 + rank)
    for idx, (label, shape, dtype) in enumerate(AR_CASES):
        x = torch.randn(shape, generator=gen, dtype=torch.float32).to(dtype=dtype, device=dev)
        ref = x.clone()
        dist.all_reduce(ref)

        got = ar.all_reduce(x)  # allocating variant (what the patched communicator calls)
        out = torch.empty_like(x)
        ar.all_reduce(x, out=out)
        check(f"AR {label} eager", torch.equal(got, ref) and torch.equal(out, ref))

        # inside a CUDA graph: deterministic output buffer, 3 replays
        static_in = x.clone()
        static_out = torch.empty_like(x)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            ar.all_reduce(static_in, out=static_out)
        ok_graph = True
        for _ in range(3):
            static_in.copy_(x)
            graph.replay()
            torch.cuda.synchronize()
            ok_graph = ok_graph and torch.equal(static_out, ref)
        # alternate double-buffer parity slot, and a non-trivial input
        static_in.copy_(2 * x)
        ref2 = 2 * x
        dist.all_reduce(ref2)
        graph.replay()
        torch.cuda.synchronize()
        ok_graph = ok_graph and torch.equal(static_out, ref2)
        check(f"AR {label} cudagraph", ok_graph)

        # first case only: capture the allocating call itself (allocation inside the graph)
        if idx == 0:
            static_in2 = x.clone()
            g2 = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g2):
                captured = ar.all_reduce(static_in2)
            ok_alloc = True
            for _ in range(2):
                static_in2.copy_(x)
                g2.replay()
                torch.cuda.synchronize()
                ok_alloc = ok_alloc and torch.equal(captured, ref)
            check("AR allocating-call captured", ok_alloc)

        # NCCL in a graph, same buffers: the production comparison
        nccl_out = x.clone()
        nccl_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(nccl_graph):
            dist.all_reduce(nccl_out)
        t_nccl = median_us(lambda: nccl_graph.replay())
        t_host = median_us(lambda: graph.replay())
        torch.cuda.synchronize()
        check(f"AR {label} after {ITERS} replays", torch.equal(static_out, ref2))
        # raw (non-LL) path, same shape, for the A/B
        saved = ar.ll_max
        ar.ll_max = 0
        raw_graph = torch.cuda.CUDAGraph()
        raw_out = torch.empty_like(x)
        with torch.cuda.graph(raw_graph):
            ar.all_reduce(static_in, out=raw_out)
        ar.ll_max = saved
        t_raw = median_us(lambda: raw_graph.replay())
        # interleave LL and raw calls (shared per-CTA sequence counters and parities)
        ok_mix = True
        for _ in range(50):
            graph.replay(); raw_graph.replay()
        torch.cuda.synchronize()
        ok_mix = torch.equal(static_out, ref2) and torch.equal(raw_out, ref2)
        check(f"AR {label} LL/raw interleaved", ok_mix)
        ll = x.numel() * x.element_size() <= ar.ll_max
        lines.append(f"| AR {label} | nccl(graph) {t_nccl:7.2f} us | raw hostar(graph) {t_raw:7.2f} us | "
                     f"{'LL' if ll else 'raw'} path(graph) {t_host:7.2f} us |")
        log(f"[rank{rank}] AR {label} done")

    # ---------------- all-gather ----------------
    for label, shape, dtype in AG_CASES:
        x = torch.randn(shape, generator=gen, dtype=torch.float32).to(dtype=dtype, device=dev)
        ref = torch.empty((world_size * shape[0],) + shape[1:], dtype=dtype, device=dev)
        dist.all_gather_into_tensor(ref, x)
        if ag is not None and ag.eligible_gather(x):
            got = ag.all_gather(x)
            check(f"AG {label}", torch.equal(got, ref), f"({x.numel() * x.element_size()} B/rank)")
            static_in = x.clone()
            static_out = torch.empty_like(ref)
            ag_graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(ag_graph):
                static_out.copy_(ag.all_gather(static_in))
            static_in.copy_(x)
            ag_graph.replay()
            torch.cuda.synchronize()
            check(f"AG {label} cudagraph", torch.equal(static_out, ref))
            t_nccl = median_us(lambda: dist.all_gather_into_tensor(ref, x))
            t_host = median_us(lambda: ag_graph.replay())
            lines.append(f"| AG {label} | nccl {t_nccl:7.2f} us | hostar {t_host:7.2f} us |")
            log(f"[rank{rank}] AG {label} done")
        else:
            over = x.numel() * x.element_size() > AG_CAP
            check(f"AG {label}", over, "(over cap -> NCCL fallback, as intended)")
            log(f"[rank{rank}] AG {label} skipped (over cap)")

    # ---------------- report ----------------
    if rank == 0:
        log("\n| case | result |")
        log("|---|---|")
        for line in lines:
            log(line)
        log(f"\nFAILURES: {failures if failures else 'none'}")
    # torch's NCCL teardown hangs when captured graphs still reference the comm, so leave
    # the process instead of destroy_process_group(); every collective above is complete.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    mp.spawn(run, args=(2, 29531), nprocs=2, join=True)
