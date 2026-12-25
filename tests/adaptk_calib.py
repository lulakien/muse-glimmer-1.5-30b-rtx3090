#!/usr/bin/env python3
"""[adaptk] Step-time table ms(streams, K) for patches/adaptk.

  adaptk_calib.py                         ~90 s of load (n parallel greedy streams, n = 1..8, more for 2, 3 and 5) on a
                                          server running with MUSE_ADAPTK_MODE=cycle and MUSE_ADAPTK_LOG
  adaptk_calib.py --fit LOG.. [--out patches/adaptk/steptable.json]   print the table; --out also writes it

Measured cells are medians. The log must hold the calibration load only: later long-context steps raise the medians.
A cell without data comes from the rows n * (K + 1) alone: 16 rows take 18.8 ms as 1 x 16 and as 4 x 4, 32 rows 25.7 as
2 x 16 and as 4 x 8. Leaving out one measured cell at a time, that guess was off by 1.1% on average and 11% at worst. humming pads rows to a multiple of 16, so each block of 16 gets its
own line; blocks above the measured ones continue at 0.6 ms per row (extrapolated).
"""
import argparse
import json
import os
import statistics as st
import sys
import threading

BLOCK = 16
STREAMS = range(1, 9)


def table(paths, least=6):
    g = {}
    for path in paths:
        with open(path) as fh:
            rows = [json.loads(l) for l in fh]
        for a, b in zip(rows, rows[1:]):
            ka, kb = {k for k, _ in a[3]}, {k for k, _ in b[3]}
            # same batch, same K twice in a row, no prefill tokens, every request verified
            if a[1] == b[1] == len(b[3]) and len(kb) == 1 and ka == kb and b[0] - a[0] < 0.2:
                k = next(iter(kb))
                if b[2] == b[1] * (k + 1):
                    g.setdefault((b[1], k), []).append((b[0] - a[0]) * 1e3)
    return {key: (st.median(v), len(v)) for key, v in sorted(g.items()) if len(v) >= least}


def fill(cells, ks):
    """{(n, k): ms} for every stream count and K: measured, or the line of its block of rows."""
    blocks = {}
    for (n, k), (ms, _) in cells.items():
        blocks.setdefault((n * (k + 1) - 1) // BLOCK, []).append((n * (k + 1), ms))

    def line(b, rows):
        x, y = zip(*blocks[b])
        slope = max(0.0, st.linear_regression(x, y).slope) if len(set(x)) > 1 else 0.35
        return st.mean(y) + slope * (rows - st.mean(x))

    def guess(rows):
        b = (rows - 1) // BLOCK
        if b in blocks:
            return line(b, rows)
        low = max((x for x in blocks if x < b), default=min(blocks))
        end = (low + 1) * BLOCK
        return line(low, end) + 0.6 * (rows - end)

    return {(n, k): cells[n, k][0] if (n, k) in cells else guess(n * (k + 1)) for n in STREAMS for k in ks}


def load_run():
    here = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, os.environ.get("BENCH", os.path.join(here, "..", "bench")))
    import common as C

    topics = ["bridges", "maps", "salt", "clocks", "glass", "ports", "paper", "tea"]
    for n in (1, 2, 3, 4, 5, 6, 7, 8, 2, 3, 5):
        prompt = lambda i: [{"role": "user", "content": f"{C.nonce('cal')} Write a long essay about the history of "  # noqa: E731
                             f"{topics[i]}."}]
        ts = [threading.Thread(target=C.stream_chat, args=(prompt(i),), kwargs=dict(
            max_tokens=480, min_tokens=480, ignore_eos=True, temperature=0.0, thinking=False)) for i in range(n)]
        [t.start() for t in ts]
        [t.join() for t in ts]
        print("streams", n, "done", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fit", nargs="+", metavar="LOG")
    ap.add_argument("--out")
    ap.add_argument("--ks", help="also fill columns for these K, e.g. 4/10 (from the row count where not measured)")
    a = ap.parse_args()
    if not a.fit:
        load_run()
        sys.exit()
    cells = table(a.fit)
    if not cells:
        sys.exit("no usable steps in the log (needs MUSE_ADAPTK_MODE=cycle and at least 6 steps per cell)")
    ks = sorted({k for _, k in cells} | {int(k) for k in (a.ks or "").split("/") if k})
    full = fill(cells, ks)
    print("ms per step; * = no data, from the row count\nstreams" + "".join(f"    K={k:<4d}" for k in ks))
    for n in STREAMS:
        print(f"{n:7d}" + "".join(f"{full[n, k]:9.2f}{' ' if (n, k) in cells else '*'}" for k in ks))
    if a.out:
        doc = {"note": "written by tests/adaptk_calib.py --fit; samples = steps behind a cell, 0 = from the row count",
               "source": [os.path.basename(p) for p in a.fit],
               "ms": {n: {k: round(full[n, k], 2) for k in ks} for n in STREAMS},
               "samples": {n: {k: cells.get((n, k), (0, 0))[1] for k in ks} for n in STREAMS}}
        with open(a.out, "w") as fh:
            json.dump(doc, fh, indent=1)
