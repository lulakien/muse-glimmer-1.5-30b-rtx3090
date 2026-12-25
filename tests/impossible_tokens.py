#!/usr/bin/env python3
"""Does the server ever sample a token that its sampling settings forbid?

Meta's settings have top_k 64, so a token of rank > 64 can never be sampled. This samples replies to long prompts with several
streams at once and scores every generated token by teacher forcing (prompt_logprobs). Greedy tests cannot see this class of
bug: on 2026-12-25 a NaN in the fp16 drafter let ~1% wrong tokens through the block verifier while all greedy checks passed.
The scoring pass rounds a little differently, so a token counts as impossible at rank > 200 AND logprob < -9.

  tests/impossible_tokens.py [--prompts FILE.jsonl] [--rounds 12] [--conc 4] [--max 500]
  --prompts: one {"messages": [...], "tools": [...]} per line, best real agent transcripts cut before an assistant turn;
             default: built-in prompts that ask for repetitive tool-call-like markup, where the drafter is most certain
Exit code 1 if any impossible token is found.
"""
import argparse
import concurrent.futures as cf
import json
import os
import sys
import time
import urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("--prompts")
ap.add_argument("--rounds", type=int, default=12)
ap.add_argument("--conc", type=int, default=4)
ap.add_argument("--max", type=int, default=500)
a = ap.parse_args()
BASE, MODEL = os.environ.get("BASE", "http://127.0.0.1:8030"), os.environ.get("MODEL", "muse-glimmer-1.5-30b")
BASH = [{"type": "function", "function": {"name": "bash", "description": "Execute a bash command", "parameters": {
    "type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}}}]
ASKS = ["List every .py file, then show setup.py, then run the tests: three separate bash calls in one reply.",
        "Write a 40-line XML file with nested <item><name/><price/></item> entries via a bash heredoc.",
        "Create a Go file with five small functions and a table-driven test, using bash heredocs.",
        "Print a JSON array of 20 objects with id, name and tags, through one bash call with python3.",
        "Refactor: use sed in several bash calls to rename getUser to fetch_user in src/, lib/ and tests/.",
        "Explain merge sort briefly, then save an implementation in Rust with bash."]


def post(path, body):
    r = urllib.request.Request(BASE + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(r, timeout=900).read())


rows = [json.loads(line) for line in open(a.prompts)] if a.prompts else [
    {"messages": [{"role": "user", "content": q}], "tools": BASH} for q in ASKS]
ids = [post("/tokenize", {"model": MODEL, "messages": r["messages"], "tools": r.get("tools"),
                          "add_generation_prompt": True})["tokens"] for r in rows]


def generate(i):
    c = post("/v1/completions", {"model": MODEL, "prompt": ids[i % len(ids)], "max_tokens": a.max, "temperature": 0.3 if i % 4 == 3 else 1.0,
                                 "top_p": 0.95, "top_k": 64, "return_token_ids": True,
                                 **({"seed": i} if i % 2 else {})})["choices"][0]  # unseeded requests take another sampler path
    return i, c["token_ids"]


def score(g):
    i, toks = g
    p = ids[i % len(ids)]
    lp = post("/v1/completions", {"model": MODEL, "prompt": p + toks, "max_tokens": 1, "temperature": 0,
                                  "prompt_logprobs": 0, "add_special_tokens": False})["choices"][0]["prompt_logprobs"]
    e = [(j, d[str(t)]) for j, (t, d) in enumerate(zip(toks, lp[len(p):]))]
    return len(toks), [(i, j, x["rank"], x["logprob"], x.get("decoded_token")) for j, x in e
                       if x["rank"] > 200 and x["logprob"] < -9]


t0 = time.time()
with cf.ThreadPoolExecutor(a.conc) as ex:
    gen = list(ex.map(generate, range(a.rounds * len(ids))))
with cf.ThreadPoolExecutor(2) as ex:
    res = list(ex.map(score, gen))
bad = [b for _, v in res for b in v]
print(f"{len(gen)} replies, {sum(n for n, _ in res)} tokens, {len(bad)} impossible, {time.time() - t0:.0f} s")
for b in bad[:20]:
    print("  reply %d position %d: rank %d, logprob %.1f, %r" % b)
sys.exit(bool(bad))
