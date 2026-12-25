"""Host all-reduce vs NCCL at Muse's multi-stream decode sizes (rows x 6656 fp16), cap raised to 1 MiB: same checks as
test_hostll.py. Run like it, with -e VLLM_HOST_ALLREDUCE_MAX_BYTES=1048576."""
import torch
import torch.multiprocessing as mp

import test_hostll as T

T.AR_CASES = [(f"fp16 {r}x6656", (r, 6656), torch.float16) for r in (1, 8, 11, 16, 24, 32, 44, 64, 78)]
T.AG_CASES = []


def run(*a):
    T.run(*a)


if __name__ == "__main__":
    mp.spawn(run, args=(2, 29531), nprocs=2, join=True)
