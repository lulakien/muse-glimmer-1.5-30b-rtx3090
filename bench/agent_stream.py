#!/usr/bin/env python3
"""ONE realistic coding-agent stream: cold prefill vs warm agent-turn extension.

A fixed system prompt (agent instructions + six tool JSON schemas) is followed by
a seeded synthetic Python-repository user message padded to the target context
size. For every size:

  cold  a fresh unique nonce at the very START of the system message -> no prefix
        cache reuse; measures cold TTFT / prefill.
  warm  exactly the same messages + the assistant's answer + a new user turn
        (agent-turn extension) -> measures prefix-hit TTFT and uncached prefill.

Forced length: min_tokens == max_tokens, ignore_eos, thinking off by default.
Decode tok/s = (completion_tokens - 1) / (last - first token chunk). Per-chunk
gaps are reported both raw and per estimated token, because speculative decoding
emits bursts; the tokens-per-chunk distribution is reported next to them.
Acceptance length comes from /metrics deltas (summed over label sets).

  agent_stream.py [--contexts short,16k,64k,131k] [--reps N] [--warmup 1]
                  [--max-tokens 256] [--sampled] [--seed 1] [--out FILE]
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

CONTEXTS = {
    "short": 2048, "2k": 2048, "4k": 4096, "8k": 8192, "16k": 16384,
    "32k": 32768, "64k": 65536, "128k": 131072, "131k": 131072,
    "262k": 262144,
}

TOOL_SCHEMAS = [
    {"type": "function", "function": {
        "name": "read_file", "description": "Read a UTF-8 file from the repository.",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string"}, "offset": {"type": "integer"},
            "limit": {"type": "integer"}}, "required": ["path"]}}},
    {"type": "function", "function": {
        "name": "write_file", "description": "Create or overwrite a file.",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string"}, "content": {"type": "string"}},
            "required": ["path", "content"]}}},
    {"type": "function", "function": {
        "name": "run_shell", "description": "Run a bash command in the workspace.",
        "parameters": {"type": "object", "properties": {
            "command": {"type": "string"}, "timeout_s": {"type": "integer"}},
            "required": ["command"]}}},
    {"type": "function", "function": {
        "name": "grep", "description": "Search repository files with a regex.",
        "parameters": {"type": "object", "properties": {
            "pattern": {"type": "string"}, "path": {"type": "string"},
            "glob": {"type": "string"}}, "required": ["pattern"]}}},
    {"type": "function", "function": {
        "name": "list_dir", "description": "List a directory tree.",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string"}, "recursive": {"type": "boolean"}},
            "required": ["path"]}}},
    {"type": "function", "function": {
        "name": "apply_patch", "description": "Apply a unified diff patch to the workspace.",
        "parameters": {"type": "object", "properties": {
            "patch": {"type": "string"}}, "required": ["patch"]}}},
]

SYSTEM = """You are a senior software engineer working as an autonomous coding agent in a git repository.
You inspect code before changing it, make minimal edits, run the relevant tests, and report exact file paths.
Never invent APIs that you have not read. When a task needs a tool, call exactly one tool per turn.

# Tools (JSON schemas)
""" + "\n".join(
    f"- {s['function']['name']}: {s['function']['description']}\n  parameters: "
    + json.dumps(s["function"]["parameters"], separators=(",", ":"))
    for s in TOOL_SCHEMAS
) + """

# Rules
1. Prefer read_file/grep/list_dir over guessing about repository contents.
2. Edits must be localized; show the unified diff in apply_patch instead of rewriting whole files.
3. Run_shell commands must be non-interactive and finish within the timeout.
4. Quote paths that contain spaces. Never delete files unless the user explicitly asks.
5. Keep the final answer short; include a bullet list of changed files and test commands.
6. If a request is ambiguous, state the assumption and proceed with the safest interpretation.

# Environment
workspace: /repo
python: 3.12
shell: bash
package manager: uv
"""

COLD_TASK = ("\n\nTask: review the repository context above. Summarize the main modules, "
             "call out any TODO or DEPLOY markers, and name the three files you would open "
             "first. Be concise and structured.\n")
WARM_TASK = ("\n\nTask: based on the same repository, propose the first three edits for "
             "adding a retry timeout to the storage layer. Give file paths and one-line "
             "reasons; do not repeat the earlier summary.\n")

AGG_KEYS = [
    "ttft_s", "ttft_content_s", "prefill_tok_s", "decode_tok_s", "wall_s",
    "prompt_tokens", "completion_tokens", "uncached_tokens", "prefix_hits",
    "prefix_hit_rate", "accept_len", "accept_rate",
    "inter_chunk_p50_ms", "inter_chunk_p90_ms", "inter_chunk_p99_ms",
    "inter_chunk_max_ms", "per_token_p50_ms", "per_token_p90_ms",
    "per_token_p99_ms", "per_token_max_ms",
    "tokens_per_chunk_p50", "tokens_per_chunk_mean", "tokens_per_chunk_max",
]


def parse_contexts(spec):
    out = []
    for part in spec.split(","):
        part = part.strip().lower()
        if not part:
            continue
        if part in CONTEXTS:
            out.append((part, CONTEXTS[part]))
        else:
            try:
                out.append((part, int(part)))
            except ValueError:
                raise SystemExit(f"unknown context size: {part!r}")
    return out


def default_reps(target, cli_reps):
    if cli_reps:
        return cli_reps
    if target >= 131072:
        return 1
    if target >= 65536:
        return 2
    return 3


def flatten(run):
    row = {k: run.get(k) for k in ("ttft_s", "ttft_content_s", "prefill_tok_s",
                                   "decode_tok_s", "wall_s", "prompt_tokens",
                                   "completion_tokens", "uncached_tokens",
                                   "prefix_hits", "prefix_hit_rate")}
    row["accept_len"] = run["spec"].get("mean_acceptance_length")
    row["accept_rate"] = run["spec"].get("accept_rate")
    chunk = run.get("chunk") or {}
    row["inter_chunk_p50_ms"] = (chunk.get("inter_chunk_ms") or {}).get("p50")
    row["inter_chunk_p90_ms"] = (chunk.get("inter_chunk_ms") or {}).get("p90")
    row["inter_chunk_p99_ms"] = (chunk.get("inter_chunk_ms") or {}).get("p99")
    row["inter_chunk_max_ms"] = (chunk.get("inter_chunk_ms") or {}).get("max")
    row["per_token_p50_ms"] = (chunk.get("per_token_ms") or {}).get("p50")
    row["per_token_p90_ms"] = (chunk.get("per_token_ms") or {}).get("p90")
    row["per_token_p99_ms"] = (chunk.get("per_token_ms") or {}).get("p99")
    row["per_token_max_ms"] = (chunk.get("per_token_ms") or {}).get("max")
    row["tokens_per_chunk_p50"] = (chunk.get("tokens_per_chunk") or {}).get("p50")
    row["tokens_per_chunk_mean"] = (chunk.get("tokens_per_chunk") or {}).get("mean")
    row["tokens_per_chunk_max"] = (chunk.get("tokens_per_chunk") or {}).get("max")
    return row


def measure(messages, args):
    common = C.SAMPLED if args.sampled else {}
    before = C.metrics_snapshot()
    res = C.stream_chat(
        messages, max_tokens=args.max_tokens, min_tokens=args.max_tokens,
        ignore_eos=True, thinking=False, timeout=7200, **common)
    after = C.metrics_snapshot()
    delta = C.MetricsDelta(before, after)
    prefix = delta.prefix_cache()
    spec = delta.spec_decode()
    tokens = delta.tokens()
    usage = res.get("usage") or {}
    prompt_tokens = int(usage.get("prompt_tokens") or 0)
    details = usage.get("prompt_tokens_details") or {}
    cached_usage = details.get("cached_tokens")
    hits = int(round(prefix["hits"]))
    effective_hits = hits if hits else int(cached_usage or 0)
    uncached = max(0, prompt_tokens - effective_hits)
    ttft = res.get("ttft_s")
    chunk = C.chunk_stats(res)
    run = {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": int(usage.get("completion_tokens") or res.get("n_output_tokens") or 0),
        "ttft_s": ttft,
        "ttft_content_s": res.get("ttft_content_s"),
        "wall_s": res.get("wall_s"),
        "decode_tok_s": res.get("decode_tok_s"),
        "finish_reason": res.get("finish_reason"),
        "prefix_queries": int(round(prefix["queries"])),
        "prefix_hits": hits,
        "cached_tokens_usage": cached_usage,
        "prefix_hit_rate": (effective_hits / prompt_tokens) if prompt_tokens else None,
        "uncached_tokens": uncached,
        "prefill_tok_s": (uncached / ttft) if (ttft and uncached) else None,
        "spec": spec,
        "server_tokens": tokens,
        "chunk": chunk,
        "text_head": (res.get("text") or "")[:200],
    }
    return run, res


def aggregate(rows):
    flat = [flatten(r) for r in rows]
    return {"runs": rows,
            "stats": C.stats_summary(flat, AGG_KEYS)}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--contexts", default="short,16k,64k,131k",
                    help="comma list: short,16k,32k,64k,131k,262k or token counts")
    ap.add_argument("--reps", type=int, default=0,
                    help="measured repeats (0 = 3/3/2/1 by size)")
    ap.add_argument("--warmup", type=int, default=1, help="discarded warmup pairs per size")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--sampled", action="store_true",
                    help="temp 0.7 / top_p 0.8 / top_k 20 / presence_penalty 1.5")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--label", default=os.environ.get("LABEL", "agent_stream"))
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "agent_stream.json"))
    args = ap.parse_args()

    model_limit = C.max_model_len()
    system_tokens = C.count_tokens(SYSTEM)
    results = {"label": args.label, "model_limit": model_limit,
               "system_prompt_tokens": system_tokens,
               "output_tokens": args.max_tokens, "sampled": args.sampled,
               "contexts": {}}
    print(f"system prompt {system_tokens} tokens; model_limit={model_limit}", flush=True)

    for label, target in parse_contexts(args.contexts):
        budget = target - system_tokens - 16
        if model_limit:
            budget = min(budget, model_limit - args.max_tokens - 32 - system_tokens)
        if budget < 256:
            print(f"skip {label}: target {target} too small for the system prompt", flush=True)
            continue
        # One user message per size, reused across reps; only the system nonce
        # changes, and it sits before every shared token.
        built = C.fit_text(budget, suffix=COLD_TASK, seed=args.seed + target)
        user_cold = built["text"]
        print(f"[{label}] target={target} user~{built['tokens']} "
              f"err={built['error_frac'] * 100:.2f}%", flush=True)
        entry = {"target_context": target, "user_budget": budget,
                 "clamped": budget < target - system_tokens - 16,
                 "user_tokens_built": built["tokens"],
                 "build_error_frac": built["error_frac"],
                 "gpu_mem_before": C.gpu_memory(),
                 "cold": None, "warm": None, "warmup_pairs": args.warmup}
        cold_rows, warm_rows = [], []
        reps = default_reps(target, args.reps)

        for warm_i in range(args.warmup):
            n = C.nonce(f"warmup-{label}")
            system = n + "\n\n" + SYSTEM
            msgs = [{"role": "system", "content": system},
                    {"role": "user", "content": user_cold}]
            run, res = measure(msgs, args)
            answer = res.get("text") or res.get("reasoning") or "(empty)"
            warm = [{"role": "system", "content": system},
                    {"role": "user", "content": user_cold},
                    {"role": "assistant", "content": answer},
                    {"role": "user", "content": WARM_TASK}]
            measure(warm, args)
            print(f"[{label}] warmup {warm_i + 1}/{args.warmup} done", flush=True)

        for rep in range(reps):
            n = C.nonce(f"cold-{label}")
            system = n + "\n\n" + SYSTEM
            cold_msgs = [{"role": "system", "content": system},
                         {"role": "user", "content": user_cold}]
            cold, cold_res = measure(cold_msgs, args)
            cold["kind"] = "cold"
            cold["cache_clean"] = cold["prefix_hits"] == 0
            cold_rows.append(cold)

            answer = cold_res.get("text") or cold_res.get("reasoning") or "(empty)"
            warm_msgs = [{"role": "system", "content": system},
                         {"role": "user", "content": user_cold},
                         {"role": "assistant", "content": answer},
                         {"role": "user", "content": WARM_TASK}]
            warm, _ = measure(warm_msgs, args)
            warm["kind"] = "warm"
            warm["cache_clean"] = warm["prefix_hits"] > 0
            warm_rows.append(warm)
            print(f"[{label}] rep {rep + 1}/{reps}: cold ttft="
                  f"{(cold['ttft_s'] or 0) * 1000:.0f}ms prefill={cold['prefill_tok_s'] or 0:.0f} tok/s; "
                  f"warm ttft={(warm['ttft_s'] or 0) * 1000:.0f}ms "
                  f"hits={warm['prefix_hits']} decode={warm['decode_tok_s'] or 0:.1f} tok/s "
                  f"AL={warm['spec'].get('mean_acceptance_length')}", flush=True)

        entry["cold"] = aggregate(cold_rows)
        entry["warm"] = aggregate(warm_rows)
        entry["gpu_mem_after"] = C.gpu_memory()
        entry["reps"] = reps
        results["contexts"][label] = entry

    C.write_result(args.out, results, args)
    print("wrote", args.out, flush=True)


if __name__ == "__main__":
    main()
