#!/usr/bin/env python3
"""[keepans] Server test; run it once with and once without the overlay, then compare the two outputs.

  server_keepans.py ids  --out F   exact token ids through /v1/completions: cached tokens, TTFT, drafter acceptance per turn
  server_keepans.py chat --out F   tool-calling agent that sends reasoning and tool_calls back as structured fields: does
                                   the re-rendered answer still match the generated tokens? ("lost" should be < 256)
  server_keepans.py idle --out F   one 64K agent waits while 4 others run 120 short turns; is it still cached? (~3 min)
BASE / MODEL / MUSE_REPO as in bench/common.py. bench/agent_stream.py and agent_replay.py cannot show the gain: they send
other text back than the server generated."""
import argparse, glob, json, os, random, statistics as st, sys, sysconfig, threading, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

SRC = sorted(f for f in glob.glob(sysconfig.get_paths()["stdlib"] + "/*.py") if os.path.getsize(f) > 8000)


def code(chars, rng):
    out = ""
    while len(out) < chars:
        out += open(rng.choice(SRC), errors="ignore").read()
    return out[:chars]


def ids_turn(ids, n, metrics=True):
    m0 = C.metrics_snapshot() if metrics else None
    t0, events = C._sse_events("/v1/completions", {
        "model": C.MODEL, "prompt": ids, "max_tokens": n, "min_tokens": n, "ignore_eos": True, "temperature": 0,
        "stream": True, "stream_options": {"include_usage": True}, "return_token_ids": True}, "completion")
    ans, usage, first = [], {}, None
    for t, ev in events:
        usage = ev.get("usage") or usage
        for ch in ev.get("choices") or []:
            if ch.get("token_ids"):
                ans += ch["token_ids"]
                first = first or t
    r = {"prompt": len(ids), "cached": (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0, "out": len(ans),
         "ttft_s": first - t0}
    if metrics:
        r["al"] = C.MetricsDelta(m0, C.metrics_snapshot()).spec_decode()["mean_acceptance_length"]
    return ans, r


def run_ids(a):
    rng, rows = random.Random(1), []
    for n, new in ((400, 500), (1000, 500), (1000, 1500), (3000, 500)):
        ids = C.tokenize(C.nonce("keepans") + code(90000, rng))[:16000]
        for k in range(a.turns + 1):
            ans, r = ids_turn(ids, n)
            r.update(answer=n, new=new, turn=k)
            rows.append(r)
            ids = ids + ans + C.tokenize(code(9000, rng), add_special_tokens=False)[:new]
        w = [r for r in rows if r["answer"] == n and r["new"] == new and r["turn"]]
        print(f"answer {n:5d}, new {new:5d}: prefilled {st.mean(r['prompt'] - r['cached'] for r in w):6.0f} tokens, "
              f"TTFT {st.median(r['ttft_s'] for r in w) * 1e3:5.0f} ms, acceptance {st.mean(r['al'] or 0 for r in w):.2f}", flush=True)
    return rows


def run_chat(a):
    rng, rows, prev = random.Random(2), [], 0
    tools = [{"type": "function", "function": {"name": "read_file", "description": "Read a file of the project.", "parameters": {
        "type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}}]
    msgs = [{"role": "system", "content": C.nonce("keepans") + "You are a coding agent. Read files one at a time with read_file."},
            {"role": "user", "content": "Read a.py, b.py, c.py and so on up to z.py, one per step. After each file say in two "
                                        "sentences what it does, then read the next one."}]
    for k in range(a.turns + 1):
        r = C.stream_chat(msgs, max_tokens=3000, ignore_eos=False, thinking=True, tools=tools)
        u = r["usage"]
        cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
        rows.append({"turn": k, "prompt": u["prompt_tokens"], "cached": cached, "out": u["completion_tokens"],
                     "lost": prev - cached, "ttft_s": r["ttft_s"], "finish": r["finish_reason"], "calls": len(r["tool_calls"])})
        print(json.dumps(rows[-1]), flush=True)
        prev = u["prompt_tokens"] + u["completion_tokens"]
        m = {"role": "assistant", "content": r["text"]}
        if r["reasoning"]:
            m["reasoning"] = r["reasoning"]
        if r["tool_calls"]:
            m["tool_calls"] = r["tool_calls"]
        msgs.append(m)
        msgs += [{"role": "tool", "tool_call_id": t["id"], "name": t["function"]["name"], "content": code(2500, rng)}
                 for t in r["tool_calls"]] or [{"role": "user", "content": "Go on with the next file."}]
    return rows


def run_idle(a):
    rng = random.Random(3)
    pool = C.tokenize(code(1500000, rng))
    cut = lambda r, n: (lambda i: pool[i:i + n])(r.randrange(len(pool) - n))  # noqa: E731
    fresh = lambda r: C.tokenize(C.nonce("idle")) + cut(r, 64000)  # noqa: E731
    ids = fresh(rng)
    ans, _ = ids_turn(ids, 64, False)
    done, lock, rows = [0], threading.Lock(), []

    def agent(seed):
        r, mine = random.Random(seed), None
        mine = fresh(r)
        while True:
            with lock:
                if done[0] >= a.idle_turns:
                    return
                done[0] += 1
            out, row = ids_turn(mine, 64, False)
            rows.append(row)
            mine = mine + out + cut(r, 2000)

    th = [threading.Thread(target=agent, args=(10 + i,)) for i in range(4)]
    [t.start() for t in th]
    [t.join() for t in th]
    _, r = ids_turn(ids + ans + cut(rng, 500), 50, False)
    r["active_misses"] = sum(x["cached"] < x["prompt"] - 5000 for x in rows) - 4  # 4 cold starts
    print(f"idle agent after {len(rows)} turns of the others: {r['cached']} of {r['prompt']} tokens cached, "
          f"TTFT {r['ttft_s']:.2f} s; misses of the active agents: {r['active_misses']}")
    return [r]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=("ids", "chat", "idle"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--turns", type=int, default=8)
    ap.add_argument("--idle-turns", type=int, default=120)
    a = ap.parse_args()
    t0 = time.time()
    rows = {"ids": run_ids, "chat": run_chat, "idle": run_idle}[a.mode](a)
    json.dump({"mode": a.mode, "wall_s": time.time() - t0, "rows": rows}, open(a.out, "w"), indent=1)
