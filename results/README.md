# Results

One folder per server configuration or experiment. Folders hold the raw JSON from `bench/` (`decode_ab.json`,
`agent_stream.json`, `nll.json`, `toolcall_parity.json`, `needle.json`, `greedy*.json`), the exact launch
(`command.txt`, `launch.txt`) and usually the server log. Profiler trace summaries are in `profile/*.md` (the raw
`.json.gz` traces are not in the repo).

## Current profiles (the README numbers)

| folder | what |
|---|---|
| `combined/c2` | final same-window A/B: previous overlay set (`tp2_base`, `g1_base`) vs + `gqa_attn,draftopt` (`tp2_cand` = general, `g1_cand` = onegpu); decode, agent stream, greedy (short and 4K/16K context), NLL, logprobs, tool calls, needles |
| `final_agent` | `launch/agent.sh` decode and agent stream |
| `combined/smoke` | `agent` and `long1m` boot checks with the round-2 overlays |
| `multi64` | concurrent agents on `launch/agent.sh`: 1 agent vs 5 agents, each a cold 64K prompt + 4 turns of 8K tool results (`bench/multi_agent.py`; the `preemptions`/`waiting` fields of this run summed extra metric series and are not meaningful, fixed in the harness since) |
| `long1m_probe` | `launch/long1m.sh`: ~1M-token needle (cold prefill) and a warm coding follow-up at 1M context |
| `w4a8/k1_kl_report.txt` | KL vs Meta's BF16 model for the default and for W4A8 (tables per slice) |

## Round 2 (audit follow-ups)

| folder | what |
|---|---|
| `combined/c1` | everything together (hostar2 prefetch, gqa_attn, fi_nosync, draftopt) vs the previous set |
| `combined/b1`, `combined/b2` | bisection of c1: which overlay (b1), which `draftopt` switch (b2) |
| `w4a8/r2_*`, `w4a8/k1_*` | W4A8 prefill: speed + gates (r2), KL (k1) |
| `attn`, `drafter`, `comms`, `mgfuse`, `pov/r2` | subagent microbenchmarks and A/B runs (see the matching `notes/*.md`) |
| `quality` | KL harness notes and hold logs (per-row `.npz` arrays not in the repo) |

## Round 1 and pov

| folder | what |
|---|---|
| `general_r1b`, `agent_r1b`, `onegpu_r1b` | full suites before the INT4 embedding, `pov` and round 2 (262K agent stream, 250K needles) |
| `verify_pov`, `pov` | `pov` A/B, splits sweep, long-prompt logprobs |
| `ab_dtype` | fp16 vs bf16 activations (NLL, logprob set vs the bf16 server: `lp_bf16.json` is the reference used by `logprob_ref.py compare`) |
| `spec` | DFlash-2 draft-length sweeps |
| `needle_probe` | needle harness budget check (256 vs 1024 answer tokens) |
| `general_r1`, `onegpu_r1` | first suites (superseded by `*_r1b`) |
