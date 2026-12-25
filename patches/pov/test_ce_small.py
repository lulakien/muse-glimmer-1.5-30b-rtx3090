"""ceAR parts below the SM path's cap (fits_part): exact vs NCCL, in pov's call order, mixed with packed host all-reduces.

  docker run --rm --gpus '"device=0,1"' --ipc=host --shm-size 4g -e NCCL_P2P_DISABLE=1 -e NCCL_CUMEM_ENABLE=0 \
    -e MUSE_POV_SPLITS=2 -e HOSTAR_P7_MAX_BYTES=1331200 -e HOSTAR_BUILD_DIR=/root/.cache/hostar-build \
    -v ~/.cache/muse-glimmer:/root/.cache -v $PWD/patches/pov:/pov:ro -v $PWD/patches/hostp7:/hostar:ro \
    --entrypoint python3 $IMAGE /pov/test_ce_small.py
"""
import os
import sys

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), "/hostar"]
import cear  # noqa: E402
import hostar  # noqa: E402

CAP, HCAP, W = 64 << 20, 1331200, 6656
STEPS = [(128, t) for t in (1, 2, 7, 8, 33, 64, 72, 99, 100, 101, 128)] + [(64, 1), (64, 64), (1, 1), (256, 128)]


def worker(rank):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT="29574")
    torch.cuda.set_device(rank)
    dev = torch.device("cuda", rank)
    dist.init_process_group("nccl", rank=rank, world_size=2, device_id=dev)
    if rank == 0:
        cear.create_shm("cear_small_test", CAP)
        hostar.create_shm("hostar_small_test", HCAP)
        hostar.ext()
    dist.barrier()
    ce = cear.CopyEngineAllReduce("cear_small_test", rank, CAP, dev, pieces=10, min_bytes=HCAP + 1)
    har = hostar.HostAllReduce("hostar_small_test", rank, HCAP, dev)
    dist.barrier()
    if rank == 0:
        os.unlink("/dev/shm/cear_small_test")
        os.unlink("/dev/shm/hostar_small_test")
    bad = torch.zeros((), dtype=torch.int64, device=dev)
    assert not ce.fits(torch.empty(64, W, dtype=torch.float16, device=dev))
    calls = 0
    for it in range(int(os.environ.get("ROUNDS", "200"))):
        rows = STEPS[it % len(STEPS)]
        g = torch.Generator(device=dev).manual_seed(it * 7919 + rank)
        attn, mlp = ([torch.randn((r, W), device=dev, generator=g).half() for r in rows] for _ in range(2))
        one = torch.randn((rows[1] % 100 + 1, W), device=dev, generator=g).half()
        refs = [t.clone() for t in (*attn, *mlp, one)]
        for r in refs:
            dist.all_reduce(r)
        assert all(ce.fits_part(t) for t in (*attn, *mlp))
        # 4 layers in the server's order: o_proj part i of the next layer starts as soon as down_proj part i is finished. Odd layers
        # swap the two tensor sets: with 2 parts the 4 host slots repeat every layer, and equal data would hide a stale read.
        k, sets = len(rows), ((attn, refs[:len(rows)]), (mlp, refs[len(rows):-1]))
        pend = [ce.start(t) for t in attn]
        for l in range(4):
            (_, oref), (m, mref) = sets[l % 2], sets[1 - l % 2]
            nxt, mh = sets[1 - l % 2][0], []
            for i in range(k):
                p, x = ce.finish_parts(pend[i])
                bad += (p + x != oref[i]).sum()
                mh.append(ce.start(m[i]))
            pend = []
            for i in range(k):
                p, x = ce.finish_parts(mh[i])
                bad += (p + x != mref[i]).sum()
                if l < 3:
                    pend.append(ce.start(nxt[i]))
            calls += 2 * k
        bad += (har.all_reduce(one) != refs[-1]).sum()  # spins on the compute stream, as the last layer's one row does
        calls += 1
    n = int(bad)
    print(f"[rank{rank}] {calls} calls, {n} wrong elements", flush=True)
    assert n == 0
    dist.destroy_process_group()


if __name__ == "__main__":
    mp.spawn(worker, nprocs=2)
