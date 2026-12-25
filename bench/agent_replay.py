#!/usr/bin/env python3
"""Replay recorded Muse tool-calling transcripts (synthetic tasks, data/quality/src/agenteval_calib.jsonl; not in git,
see data/quality/MANIFEST.md) against a server. ~2 minutes; one run resolves differences of about 4%.

What agent_stream.py / multi_agent.py do not cover: `tools=` requests, thinking at the default effort, Meta's sampling
(T 1.0, top_p 0.95, top_k 64), natural stops (no min_tokens / ignore_eos), many short turns, edits that copy text.

Every turn sends the RECORDED history (so prompts are the same in every A/B run) and lets the server answer; the answer
is measured and thrown away. return_token_ids gives one chunk per engine step with exact token counts, also while the
tool parser holds a call back. Steps are labelled reasoning / reply / call.
Headline = ms per standard turn: median warm TTFT + 270 reasoning + 145 call tokens (about the mix of the 310 recorded
turns), so different answer lengths do not move the score. The number of turns is fixed, not the time.

  agent_replay.py --out FILE [--effort xhigh] [--greedy] [--haystack 16000] [--seeds 1]
"""
import argparse, json, os, random, statistics as st, sys, threading, time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "bench"))
import common as C  # noqa: E402

SRC = os.path.join(REPO, "data", "quality", "src")
SOLO = ["c39_event_sourcing", "c33_build_graph", "c21_cidr_member"]           # 26 turns, ~8K output tokens
MULTI = ["c37_vending", "c30_table_query", "c25_log_records"]                 # 3 agents at once
MIX = {"reasoning": 270, "call": 145}


def jl(name):
    with open(os.path.join(SRC, name)) as fh:
        return [json.loads(l) for l in fh]


def haystack(tokens, seed):
    """Public code files as earlier read_file calls (real files, not agent_stream's six repeated templates)."""
    docs = [r for r in jl("static.jsonl") if r["slice"] == "code"]
    random.Random(seed).shuffle(docs)
    msgs, used = [{"role": "user", "content": "First read the vendored files, one at a time."}], 0
    for i, d in enumerate(docs * 8):
        text = d["text"][: max(400, int((tokens - used) * 3.6))]
        cid = f"call_h{i}"
        msgs += [{"role": "assistant", "content": "", "tool_calls": [{"id": cid, "type": "function", "function": {
                     "name": "read_file", "arguments": json.dumps({"path": f"vendor/{i:02d}_{d['source']}"})}}]},
                 {"role": "tool", "tool_call_id": cid, "name": "read_file", "content": text}]
        used += len(text) / 3.6
        if used >= tokens:
            break
    return msgs + [{"role": "assistant", "content": "Read. What should I change?"}]


def turn(msgs, tools, a, seed, single):
    body = {"model": C.MODEL, "messages": msgs, "tools": tools, "tool_choice": "auto", "max_tokens": a.max_tokens,
            "stream": True, "stream_options": {"include_usage": True}, "return_token_ids": True, "seed": seed,
            "chat_template_kwargs": {"reasoning_effort": a.effort},
            **({"temperature": 0.0} if a.greedy else {"temperature": 1.0, "top_p": 0.95, "top_k": 64})}
    m0 = C.metrics_snapshot() if single else None
    t0, events = C._sse_events("/v1/chat/completions", body, "chat")
    steps, usage, finish, last, names = [], {}, None, None, []
    for t, ev in events:
        usage = ev.get("usage") or usage
        for ch in ev.get("choices") or []:
            finish = ch.get("finish_reason") or finish
            d = ch.get("delta") or {}
            names += [x["function"]["name"] for x in d.get("tool_calls") or [] if (x.get("function") or {}).get("name")]
            n = len(ch.get("token_ids") or [])
            if not n:
                continue
            kind = "reasoning" if (d.get("reasoning") or d.get("reasoning_content")) else "reply" if d.get("content") else "call"
            steps.append((kind, n, None if last is None else (t - last) * 1e3))
            last = t
    r = {"prompt": usage.get("prompt_tokens"), "out": usage.get("completion_tokens"), "finish": finish, "tools": names,
         "cached": (usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
         "wall_s": (events[-1][0] - t0) if events else None, "steps": steps,
         "ttft_s": next((t - t0 for t, ev in events for ch in ev.get("choices") or [] if ch.get("token_ids")), None)}
    if m0:
        d = C.MetricsDelta(m0, C.metrics_snapshot())
        r["al"] = d.spec_decode()["mean_acceptance_length"]
        r["server_prefill_s"] = d.total("request_prefill_time_seconds_sum")   # TTFT minus this = HTTP, template, tokenizer
    return r


def play(rec, a, hay, seed, single, out):
    msgs = [dict(m) for m in rec["messages"]]
    msgs[0] = {"role": "system", "content": C.nonce("replay") + msgs[0]["content"]}
    hist = [msgs[0]] + hay
    k = 0
    for m in msgs[1:]:
        if m["role"] == "assistant":
            r = turn(hist, rec["tools"], a, seed * 1000 + k, single)
            r.update(task=rec["id"], turn=k, cold=k == 0)
            out.append(r)
            k += 1
        hist.append(m)


def copy_probe(a, tools):
    """Whole-file rewrite with one changed line: nearly all output tokens are in the prompt (upper bound for copy drafts)."""
    text = [r for r in jl("static.jsonl") if r["source"] == "cpython"][0]["text"][:3600]
    msgs = [{"role": "system", "content": C.nonce("copy") + "You are a coding agent."},
            {"role": "user", "content": f"File lib/mod.py:\n```\n{text}\n```\nAdd the comment `# reviewed` as the first line and "
                                        "write the complete file back with write_file. Change nothing else."}]
    return turn(msgs, tools, a, 5, True)


def table(rows):
    res = {}
    for kind in ("reasoning", "reply", "call"):
        s = [(n, g) for r in rows for k, n, g in r["steps"] if k == kind and g is not None]
        if s:
            tok, ms = sum(n for n, _ in s), sum(g for _, g in s)
            res[kind] = {"tokens": tok, "tok_per_step": tok / len(s), "ms_per_tok": ms / tok, "tok_s": 1e3 * tok / ms,
                         "step_ms_p50": st.median(g for _, g in s), "gap_ms_max": max(g for _, g in s)}
    warm = [r["ttft_s"] for r in rows if not r["cold"] and r["ttft_s"]]
    res["ttft_warm_s"] = {"p50": st.median(warm), "max": max(warm)} if warm else None
    res["ttft_cold_s"] = [round(r["ttft_s"], 2) for r in rows if r["cold"] and r["ttft_s"]]
    res["uncached_warm_p50"] = st.median(r["prompt"] - (r["cached"] or 0) for r in rows if not r["cold"]) if warm else None
    res["turns"], res["out_tokens"] = len(rows), sum(r["out"] or 0 for r in rows)
    res["no_tool_call"] = sum(not r["tools"] for r in rows)
    res["truncated"] = sum(r["finish"] == "length" for r in rows)
    if warm and all(k in res for k in MIX):
        res["std_turn_ms"] = 1e3 * res["ttft_warm_s"]["p50"] + sum(n * res[k]["ms_per_tok"] for k, n in MIX.items())
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--effort", default="xhigh")
    ap.add_argument("--greedy", action="store_true")
    ap.add_argument("--haystack", type=int, default=16000)
    ap.add_argument("--max-tokens", type=int, default=1200)
    ap.add_argument("--seeds", type=int, default=1)
    a = ap.parse_args()
    recs = {r["id"]: r for r in jl("agenteval_calib.jsonl")}
    t0 = time.time()
    solo, multi, hay = [], [], haystack(a.haystack, 1)
    for s in range(a.seeds):
        for name in SOLO:
            play(recs[name], a, hay, s + 1, True, solo)
    copy = dict(copy_probe(a, recs[SOLO[0]]["tools"]), cold=True)
    th = [threading.Thread(target=play, args=(recs[n], a, haystack(a.haystack // 2, 10 + i), 9, False, multi))
          for i, n in enumerate(MULTI)]
    [t.start() for t in th]
    [t.join() for t in th]
    res = {"solo": table(solo), "copy_probe": table([copy]), "three_agents": table(multi), "wall_s": time.time() - t0}
    print(json.dumps(res, indent=1, default=lambda x: round(x, 3)))
    C.write_result(a.out, {**res, "turns": {"solo": solo, "copy": copy, "multi": multi}}, a)


if __name__ == "__main__":
    main()
