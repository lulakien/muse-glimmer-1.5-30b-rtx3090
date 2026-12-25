#!/usr/bin/env python3
"""Rare request types mixed on a running server: nothing may crash, hang, leak KV blocks or return corrupted text.

  stress.py [--minutes 8] [--workers 12] [--ctx 60000] [--seed 0] [--skip logprobs]      (BASE = server, default http://127.0.0.1:8030)

Each worker sends random requests: JSON schema, copying a code out of a long prompt (greedy), sampled arithmetic with
thinking, penalties, logprobs, n = 2, forced tool calls, stop strings, one-token answers, growing chats, /v1/messages with
an inline system reminder, and streams cut off at a random moment (often while the prompt is still being read). Answers
that can be checked are checked. At the end the queue and the KV pool must be empty. Exit code 1 on any failure.
"""
import argparse
import collections
import http.client
import json
import os
import random
import re
import sys
import threading
import time
import urllib.parse
import urllib.request

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--minutes", type=float, default=8)
ap.add_argument("--workers", type=int, default=12)
ap.add_argument("--ctx", type=int, default=60000, help="longest filler in tokens (about)")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--long", type=int, default=0, help="weight of 1,500-6,000 token answers (16 other entries)")
ap.add_argument("--skip", default="", help="request types to leave out, e.g. logprobs for launch/onegpu.sh")
args = ap.parse_args()
BASE = os.environ.get("BASE", "http://127.0.0.1:8030")
U = urllib.parse.urlsplit(BASE)
M = os.environ.get("MODEL", "muse-glimmer-1.5-30b")
FAST = {"chat_template_kwargs": {"reasoning_effort": "low"}}
done, bad, soft, lock = collections.Counter(), [], collections.Counter(), threading.Lock()


def post(path, body, cut=None, timeout=900):
    """The parsed answer; with cut (seconds) a stream that is dropped after that time."""
    c = http.client.HTTPConnection(U.hostname, U.port, timeout=timeout)
    try:
        if cut is not None:
            body = {**body, "stream": True}
        c.request("POST", path, json.dumps(body), {"Content-Type": "application/json", "anthropic-version": "2023-06-01"})
        if cut is not None:
            c.sock.settimeout(cut)
            try:
                r = c.getresponse()
                t = time.time()
                while time.time() - t < cut and r.readline():
                    pass
            except TimeoutError:
                pass
            return None
        r = c.getresponse()
        text = r.read()
        if r.status != 200:
            raise RuntimeError(f"HTTP {r.status}: {text[:300]!r}")
        return json.loads(text)
    finally:
        c.close()


def filler(rng, tokens):
    return "\n".join(f"def step_{rng.randrange(10**6)}(x):\n    return x * {rng.randrange(999)} + {rng.randrange(999)}"
                     for _ in range(max(1, tokens // 24)))


def chat(messages, **kw):
    return post("/v1/chat/completions", {"model": M, "messages": messages, "max_tokens": 1500, **FAST, **kw})


def content(r, i=0):
    ch = r["choices"][i]
    return ch["message"].get("content") or "", ch["finish_reason"]


def user(text):
    return [{"role": "user", "content": text}]


def need(ok, what, finish="stop"):
    if ok:
        return
    if finish == "length":  # ran out of tokens while thinking: not a wrong answer
        soft["cut at max_tokens"] += 1
        return
    raise AssertionError(what)


def json_schema(rng):
    schema = {"type": "object", "properties": {"name": {"type": "string"}, "age": {"type": "integer"},
              "tags": {"type": "array", "items": {"type": "string"}, "minItems": 2, "maxItems": 4}},
              "required": ["name", "age", "tags"], "additionalProperties": False}
    r = chat(user(filler(rng, rng.choice([20, 3000])) + "\nInvent a person (name, age, 2 to 4 tags) as JSON."),
             temperature=rng.choice([0, 1.0]), response_format={"type": "json_schema", "json_schema": {"name": "p", "schema": schema}})
    t, f = content(r)
    if f == "length":
        return need(False, "", f)
    d = json.loads(t)
    need(set(d) == {"name", "age", "tags"} and isinstance(d["age"], int) and 2 <= len(d["tags"]) <= 4, f"schema: {t[:200]}")


def copy_code(rng):
    code = f"{rng.randrange(16**10):010x}"
    n = int(args.ctx * rng.random() ** 2) + 100
    a = filler(rng, n // 2) + f"\n# release code: {code}\n" + filler(rng, n // 2)
    t, f = content(chat(user(a + "\nWhat is the release code in the comment above? Answer with the code only."), temperature=0))
    need(code in t, f"code {code} not in {t[:200]!r} ({n} tokens)", f)


def arithmetic(rng, **kw):
    a, b = rng.randrange(100, 999), rng.randrange(100, 999)
    r = chat(user(f"What is {a} + {b}? Answer with the number only."), temperature=1.0, top_p=0.95, top_k=64, **kw)
    for i in range(len(r["choices"])):
        t, f = content(r, i)
        need(str(a + b) in t.replace(",", ""), f"{a}+{b} -> {t[:100]!r} {kw}", f)
    return r


def penalties(rng):
    arithmetic(rng, presence_penalty=0.5, frequency_penalty=0.2, repetition_penalty=1.02, min_p=0.02)


def logprobs(rng):
    r = arithmetic(rng, logprobs=True, top_logprobs=3)
    lp = (r["choices"][0].get("logprobs") or {}).get("content") or []
    need(lp and all(x["logprob"] <= 1e-6 for x in lp), "logprobs missing or positive")


def two(rng):
    need(len(arithmetic(rng, n=2, seed=rng.randrange(1000))["choices"]) == 2, "n=2")


def tool(rng):
    city = rng.choice(["Ankara", "Oslo", "Lima", "Hanoi"])
    fn = {"type": "function", "function": {"name": "get_weather", "description": "Weather of a city", "parameters": {
        "type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}, "required": ["city", "days"]}}}
    r = chat(user(f"Use the tool to get the weather in {city} for {rng.randrange(2, 9)} days."), temperature=1.0, tools=[fn])
    calls = r["choices"][0]["message"].get("tool_calls") or []
    need(calls and json.loads(calls[0]["function"]["arguments"]).get("city") == city, f"tool call: {str(r)[:300]}",
         r["choices"][0]["finish_reason"])


def stop(rng):
    r = post("/v1/completions", {"model": M, "prompt": "1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11,", "max_tokens": 200, "temperature": 0, "stop": [" 20,"]})
    t = r["choices"][0]["text"]
    need("19," in t and "20," not in t, f"stop string: {t[:120]!r}")


def one_token(rng):
    r = post("/v1/completions", {"model": M, "prompt": filler(rng, rng.choice([50, 900, 5000])), "max_tokens": 1, "temperature": rng.choice([0, 1])})
    need(r["usage"]["completion_tokens"] == 1, "one token")


def turns(rng):
    code = f"{rng.randrange(16**8):08x}"
    msgs = user(filler(rng, int(args.ctx / 3 * rng.random())) + f"\nRemember the word {code}. Say OK.")
    for i in range(rng.randrange(2, 5)):
        t, f = content(chat(msgs, temperature=rng.choice([0, 1.0])))
        msgs = msgs + [{"role": "assistant", "content": t or "OK"},
                       {"role": "user", "content": filler(rng, rng.choice([30, 600, 2000])) + "\nWhich word did I ask you to remember? Only the word."}]
    t, f = content(chat(msgs, temperature=0))
    need(code in t, f"chat forgot {code}: {t[:150]!r}", f)


def anthropic(rng):
    a, b = rng.randrange(100, 999), rng.randrange(100, 999)
    r = post("/v1/messages", {"model": M, "max_tokens": 1500, "system": "Be brief.", "messages": user(f"What is {a} + {b}? Number only.")
             + [{"role": "system", "content": "<system-reminder>The user likes short answers.</system-reminder>"}]})
    t = "".join(x.get("text", "") for x in r["content"])
    need(str(a + b) in t.replace(",", ""), f"messages: {t[:200]!r}", "length" if r["stop_reason"] == "max_tokens" else "stop")


def cut(rng):
    n = int(args.ctx * rng.random())
    post("/v1/chat/completions", {"model": M, "messages": user(filler(rng, n) + "\nExplain this code in detail."), "max_tokens": 4000,
                                  "temperature": rng.choice([0, 1.0]), "n": rng.choice([1, 1, 1, 2])}, cut=rng.choice([0.05, 0.3, 1, 3, 8]))


def long_answer(rng):
    """Only with --long: answers that outgrow a small KV pool, so that running requests get preempted."""
    code, n = f"{rng.randrange(16**8):08x}", rng.randrange(1500, 6000)
    r = post("/v1/completions", {"model": M, "prompt": filler(rng, rng.randrange(200, 9000)) + f"\n# the word is {code}\n# the word is",
                                 "max_tokens": n, "ignore_eos": True, "temperature": rng.choice([0, 1.0])})
    need(r["usage"]["completion_tokens"] == n, f"{r['usage']['completion_tokens']} of {n} tokens")


KINDS = [json_schema, copy_code, copy_code, arithmetic, penalties, logprobs, two, tool, stop, one_token, turns, turns, anthropic, cut, cut, cut]
KINDS += [long_answer] * args.long
KINDS = [k for k in KINDS if k.__name__ not in args.skip.split(",")]


def metric(name):
    text = urllib.request.urlopen(BASE + "/metrics", timeout=30).read().decode()
    return sum(float(x) for x in re.findall(rf"^vllm:{name}(?:\{{[^}}]*\}})? ([0-9.eE+-]+)$", text, re.M))


def worker(w, end):
    rng = random.Random(args.seed * 1000 + w)
    while time.time() < end and len(bad) < 20:
        kind = rng.choice(KINDS)
        try:
            kind(rng)
            with lock:
                done[kind.__name__] += 1
        except Exception as e:  # noqa: BLE001
            with lock:
                bad.append(f"{kind.__name__}: {type(e).__name__}: {str(e)[:400]}")
                print("FAIL", bad[-1], flush=True)
            if isinstance(e, ConnectionRefusedError):
                return


pre = metric("num_preemptions_total")
end = time.time() + args.minutes * 60
ts = [threading.Thread(target=worker, args=(w, end), daemon=True) for w in range(args.workers)]
[t.start() for t in ts]
peak = 0
while any(t.is_alive() for t in ts) and time.time() < end + 900:
    time.sleep(2)
    try:
        peak = max(peak, metric("kv_cache_usage_perc"))
    except OSError:
        break
if any(t.is_alive() for t in ts):
    bad.append("requests still open 15 minutes after the end")
time.sleep(5)
try:
    left = {k: metric(k) for k in ("num_requests_running", "num_requests_waiting", "kv_cache_usage_perc")}
    if any(v > 0.001 for v in left.values()):
        bad.append(f"not empty at the end: {left}")
    print(f"preemptions {metric('num_preemptions_total') - pre:.0f}, peak KV use {100 * peak:.0f}%, at the end {left}")
except OSError as e:
    bad.append(f"server gone: {e}")
print(f"{sum(done.values())} ok {dict(done)}, {dict(soft)}, {len(bad)} failed")
print("\n".join(bad[:20]))
sys.exit(bool(bad))
