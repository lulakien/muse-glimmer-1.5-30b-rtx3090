#!/usr/bin/env python3
"""[had8] patches/had8/had8_gemm.cu against vLLM's cutlass_scaled_mm: bit equality on random INT8 data, and sustained time.

One idle GPU, inside the image (~1.5 min with the compile):
  source launch/image.env; docker run --rm --gpus '"device=0"' --ipc=host -v $PWD:/r:ro -e PYTHONDONTWRITEBYTECODE=1 \\
    -e HAD8_CACHE_DIR=/tmp/had8 --entrypoint python3 $IMAGE /r/tests/had8_gemm_bench.py
"""
import os
import statistics
import sys
import time

import torch
import vllm._custom_ops  # noqa: F401  (registers torch.ops._C)

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "patches", "had8"))
import muse_had8 as h  # noqa: E402

for n, k in ((19968, 6656), (6656, 9984)):  # gate_up and down, per GPU of two
    for m in (640, 1024, 1280, 1408, 1536, 2048):
        g = torch.Generator("cuda").manual_seed(m)
        q = torch.randint(-127, 128, (m, k), dtype=torch.int8, device="cuda", generator=g)
        w = torch.randint(-127, 128, (n, k), dtype=torch.int8, device="cuda", generator=g)
        sc, wsc = (torch.rand(x, 1, device="cuda", generator=g) * 1e-4 for x in (m, n))
        run = {o: (lambda o=o: h.gemm(q, sc, w, wsc, n, k, own=o)) for o in (False, True)}
        same, t = torch.equal(run[False](), run[True]()), {False: [], True: []}
        for r in range(5):
            for o, f in run.items():  # ~0.3 s each, alternating, so both see the same clocks
                torch.cuda.synchronize()
                c, t0 = 0, time.perf_counter()
                while time.perf_counter() - t0 < 0.3:
                    for _ in range(20):
                        f()
                    torch.cuda.synchronize()
                    c += 20
                if r:
                    t[o].append((time.perf_counter() - t0) / c * 1e6)
        a, b = (statistics.median(t[o]) for o in (False, True))
        print(f"{n}x{k} rows {m}: vLLM {a:.0f} us, ours {b:.0f} us ({100 * (b / a - 1):+.1f}%), bits {'equal' if same else 'DIFFER'}", flush=True)
