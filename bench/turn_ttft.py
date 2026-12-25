#!/usr/bin/env python3
"""TTFT of follow-up turns: a cached prefix plus N new tokens (token-id prompts, so no tokenizer or template time).

usage: turn_ttft.py [--prefix 16384] [--new 256,512,768,1000,1500,3000,8000] [--reps 5] [--out FILE]
The prefix is sent once; every measured request is that prefix + N fresh random tokens, one output token.
"""
import argparse
import http.client
import json
import os
import random
import statistics
import time
import urllib.parse

ap = argparse.ArgumentParser()
ap.add_argument("--prefix", type=int, default=16384)
ap.add_argument("--new", default="256,512,768,1000,1500,3000,8000")
ap.add_argument("--reps", type=int, default=5)
ap.add_argument("--out")
args = ap.parse_args()
URL = urllib.parse.urlsplit(os.environ.get("BASE", "http://127.0.0.1:8030"))
MODEL = os.environ.get("MODEL", "muse-glimmer-1.5-30b")
rng = random.Random(time.time_ns())


def toks(n):
    return [rng.randrange(1000, 100000) for _ in range(n)]


def ttft(prompt):
    c = http.client.HTTPConnection(URL.hostname, URL.port, timeout=600)
    body = json.dumps({"model": MODEL, "prompt": prompt, "max_tokens": 1, "temperature": 0, "stream": True})
    t = time.perf_counter()
    c.request("POST", "/v1/completions", body, {"Content-Type": "application/json"})
    r = c.getresponse()
    assert r.status == 200, r.read()[:500]
    line = r.readline()
    dt = time.perf_counter() - t
    assert line.startswith(b"data:"), line
    r.read()
    c.close()
    return dt


base = toks(args.prefix)
print(f"cold {args.prefix}: {ttft(base) * 1e3:.0f} ms")
out = {}
for n in map(int, args.new.split(",")):
    v = [ttft(base + toks(n)) * 1e3 for _ in range(args.reps)]
    out[n] = {"median_ms": statistics.median(v), "min_ms": min(v), "max_ms": max(v)}
    print(f"+{n:5d} new tokens: median {out[n]['median_ms']:.0f} ms  (min {min(v):.0f}, max {max(v):.0f})", flush=True)
if args.out:
    json.dump({"prefix": args.prefix, "turns": out}, open(args.out, "w"), indent=1)
