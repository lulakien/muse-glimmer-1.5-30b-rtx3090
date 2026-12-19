#!/usr/bin/env python3
"""1 Hz GPU + host telemetry CSV logger.

Samples per GPU: power draw, SM clock, memory clock, utilization, VRAM used/total,
temperature; plus host RAM used/total. Long format, one row per GPU per tick
(a single host-RAM-only row when nvidia-smi is unavailable). SIGTERM/SIGINT flush
and exit, so run_suite.sh can background it and kill it at the end.

  telemetry.py --out results/LABEL/telemetry.csv [--interval 1.0] [--duration 0]
"""
import argparse
import csv
import os
import signal
import subprocess
import sys
import threading
import time
from datetime import datetime

FIELDS = ["ts", "epoch", "gpu_index", "gpu_name", "power_w", "clock_sm_mhz",
          "clock_mem_mhz", "util_pct", "mem_used_mib", "mem_total_mib",
          "temp_c", "host_ram_used_mib", "host_ram_total_mib"]
QUERY = ("index,name,power.draw,clocks.sm,clocks.mem,utilization.gpu,"
         "memory.used,memory.total,temperature.gpu")

_stop = threading.Event()


def _on_signal(signum, frame):
    _stop.set()


def host_ram():
    try:
        vals = {}
        with open("/proc/meminfo") as f:
            for line in f:
                k, v = line.split(":", 1)
                vals[k] = int(v.split()[0])
        total = vals.get("MemTotal", 0) // 1024
        avail = vals.get("MemAvailable", 0) // 1024
        return total - avail, total
    except OSError:
        return "", ""


def gpu_rows():
    try:
        p = subprocess.run(["nvidia-smi", f"--query-gpu={QUERY}",
                            "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.SubprocessError):
        return []
    if p.returncode != 0:
        return []
    rows = []
    for line in p.stdout.splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) < 9:
            continue
        rows.append({
            "gpu_index": parts[0], "gpu_name": parts[1],
            "power_w": parts[2], "clock_sm_mhz": parts[3],
            "clock_mem_mhz": parts[4], "util_pct": parts[5],
            "mem_used_mib": parts[6], "mem_total_mib": parts[7],
            "temp_c": parts[8],
        })
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--interval", type=float, default=1.0)
    ap.add_argument("--duration", type=float, default=0.0,
                    help="seconds; 0 = until SIGTERM")
    args = ap.parse_args()

    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGINT, _on_signal)
    parent = os.path.dirname(os.path.abspath(args.out))
    os.makedirs(parent, exist_ok=True)
    new = not os.path.exists(args.out) or os.path.getsize(args.out) == 0
    f = open(args.out, "a", newline="")
    writer = csv.DictWriter(f, fieldnames=FIELDS)
    if new:
        writer.writeheader()
        f.flush()
    print(f"telemetry -> {args.out} ({args.interval:.2f}s)", flush=True)
    started = time.time()
    last = 0.0
    while not _stop.is_set():
        remain = args.interval - (time.time() - last)
        if remain > 0:
            _stop.wait(remain)
        if _stop.is_set():
            break
        last = time.time()
        ram_used, ram_total = host_ram()
        ts = datetime.now().astimezone().isoformat(timespec="milliseconds")
        gpus = gpu_rows()
        if not gpus:
            gpus = [{}]
        for g in gpus:
            row = {k: "" for k in FIELDS}
            row.update(g)
            row.update(ts=ts, epoch=round(time.time(), 3),
                       host_ram_used_mib=ram_used, host_ram_total_mib=ram_total)
            writer.writerow(row)
        f.flush()
        if args.duration and time.time() - started >= args.duration:
            break
    f.close()
    print("telemetry stopped", flush=True)


if __name__ == "__main__":
    main()
