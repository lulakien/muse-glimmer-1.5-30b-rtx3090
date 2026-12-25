# Muse Glimmer 1.5 bench (RTX 3090, vLLM, stdlib only)

Carried over from the sibling Qwen4-35B-A3B recipe, with additions for this model.

Client harness for the OpenAI-compatible server at `http://127.0.0.1:8030`
(served model `muse-glimmer-1.5-30b`). Set `BASE` / `MODEL` to point elsewhere.
No pip deps; every number is client-side against `/v1/*`, `/tokenize`, `/metrics`.

| file | what it does |
|---|---|
| `common.py` | HTTP/SSE clients, TTFT/chunk timings, `/tokenize` filler builder (synthetic Python repo, ±0.5% binary search), `/metrics` deltas, JSON+metadata writer |
| `agent_stream.py` | one coding-agent stream: cold vs warm agent-turn extension at short/16K/64K/131K (262K on request); TTFT, prefill, decode, chunk gaps, spec acceptance, VRAM |
| `decode_ab.py` | prose/code decode at 1 and 4 streams, greedy and sampled, 512 forced tokens, acceptance from `/metrics`; pass `--label` per server config |
| `toolcall_parity.py` | streamed vs non-streamed tool calls (weather + multi-line shell), fragment reassembly, exits 1 on mismatch |
| `needle.py` | 3 random codes at 10/50/90% depth in the code haystack; recall k/3, TTFT, total |
| `greedy_ref.py` | 8 fixed prompts, greedy token strings + logprobs; `record` / `compare` for config A/B |
| `nll.py` | teacher-forced NLL/PPL on the reference recipe's 6 texts (published 0.979) |
| `telemetry.py` | 1 Hz GPU power/clocks/util/VRAM/temp + host RAM CSV; stops on SIGTERM |
| `concurrency.py` | 1/2/4/8 concurrent streams (aggregate + per-stream) and a second agent joining with a cold long prompt (first agent's stall, newcomer TTFT) |
| `logprob_ref.py` | teacher-forced per-token logprobs on fixed texts (~4.2K tokens); `record` / `compare` for numerics A/B against an A/A noise floor |
| `summarize.py` | one-row-per-metric markdown; `compare` two result dirs |
| `greedy_long.py` | greedy decode at 4K/16K context (past the 2,048-token sliding window); `compare` reports drift only before the first divergence |
| `long_probe.py` | one cold ~N-token needle prompt (e.g. 1M) + a warm coding follow-up: TTFT, recall, decode tok/s and acceptance at that depth |
| `kl_ref.py` | teacher-forced KL vs Meta's BF16 model over `data/quality/corpus.jsonl` (`record` the reference, `compare` a server, `report` with bootstrap CIs; `notes/quality.md`) |
| `spec_al_bench.py` | speculative acceptance per dataset (MT-Bench, HumanEval, GSM8K, MBPP in `data/`) |
| `multi_agent.py` | several agents at once: a cold 64K start each, then turns with 8K-token tool results; TTFT, decode per agent, needles |
| `turn_ttft.py` | time to first token of a follow-up turn: 16K cached prefix + 256 ... 8,000 new tokens |
| `turn_ref.py` | next-token distributions of follow-up turns (cached prefix + N new tokens): `record` / `compare` two builds, with a noise floor |
| `turn_cache.py` | what the prefix cache keeps between agent turns: exact-token turns, a real tool-calling loop, one idle agent beside four active ones |
| `agent_replay.py` | recorded tool-calling transcripts replayed with thinking and Meta's sampling; tok/s and tokens per step for reasoning and tool calls (needs the local corpus, not in git) |
| `run_suite.sh` | telemetry, decode_ab, agent_stream, toolcall_parity, needle, greedy_ref, nll and `summary.md` into `results/LABEL/` |

```bash
python3 bench/agent_stream.py --contexts short,16k,64k,131k --out results/run/agent_stream.json
python3 bench/agent_stream.py --contexts 262k --sampled --reps 1
python3 bench/decode_ab.py --label mtp1 --tokens 512 --out results/run/decode_ab.json
python3 bench/toolcall_parity.py --out results/run/toolcall_parity.json
python3 bench/needle.py --lengths 16000,64000,128000 --out results/run/needle.json
python3 bench/greedy_ref.py record  --out results/greedy_ref_baseline.json
python3 bench/greedy_ref.py compare --ref results/greedy_ref_baseline.json --out results/run/greedy.json
python3 bench/nll.py --out results/run/nll.json
python3 bench/telemetry.py --out results/run/telemetry.csv &
python3 bench/summarize.py results/run --out results/run/summary.md
python3 bench/summarize.py compare results/mtp1 results/mtp3
bash bench/run_suite.sh LABEL          # CONTEXTS=... NEEDLES=... overrides
```

Metric definitions:

- **TTFT** = first content *or* reasoning chunk − request sent (client-side; includes
  HTTP, tokenization, queue and prefill). `ttft_content_s` is recorded separately.
- **Prefill tok/s** = `prompt_tokens / TTFT` for a cold request; for warm requests
  `(prompt_tokens - prefix_hit_tokens) / TTFT`. Derived from TTFT, so it is an
  upper-bound-ish estimate, not a kernel rate.
- **Decode tok/s** = `(n_out - 1) / (t_last_token_chunk - t_first_token_chunk)`;
  TTFT and prefill are excluded.
- **Acceptance length (AL)** = `1 + accepted_tokens / drafts` from `/metrics`
  deltas (summed over all label sets); per-position rates = accepted at that
  position / drafts. AL is `null` when spec decode is off.
- **Chunk gaps**: raw ms between token chunks and ms per estimated token; bursts
  from spec decode are why `tokens_per_chunk` is reported alongside.

Rules: unique nonce at the *start* of every cold prompt (system message for
agent runs); forced lengths (`min_tokens == max_tokens`, `ignore_eos`, temp 0,
thinking off) and verify `finish_reason == length`; report actual prefix hits;
warmups are discarded; never compare 4-stream aggregate tok/s with
single-stream decode tok/s — different denominators.
