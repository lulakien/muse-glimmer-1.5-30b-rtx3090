# Results

One folder per server configuration or experiment. Folders hold the raw JSON from `bench/` (`decode_ab.json`,
`agent_stream.json`, `nll.json`, `toolcall_parity.json`, `needle.json`, `greedy*.json`), the exact launch
(`command.txt`, `launch.txt`) and usually the server log. Profiler trace summaries are in `profile/*.md` (the raw
`.json.gz` traces are not in the repo).

## Round 3 (the README numbers)

Write-up: [`notes/round3.md`](../notes/round3.md), [`notes/had8.md`](../notes/had8.md).

| folder | what |
|---|---|
| `round3c/release`, `release1`, `long1m` | **the shipped profiles (2 GPUs, 1 GPU, 1M): the README numbers** |
| `round3c/tests` | the last A/B tests: chunk size, cache steps, short turns, MLP fusions, repeatability, verifier |
| `round3b/release`, `round3b/g1_speed`, `round3b/g1_quality` | the 2-GPU and 1-GPU profiles one day earlier: speed and all quality gates |
| `round3b/r2_general`, `r2_agent`, `r2_onegpu` | the version published on 2026-12-20, measured again with the new benches ("before" in the README) |
| `round3b/release_sched` | five agents, replay, needles and tool calls again after the last `prefillsched` fixes |
| `round3b/ship` | the same 2-GPU profile before the last kernel changes |
| `round3b/stress` | rare request types mixed for 7-10 minutes, once with a very small KV pool (`tests/stress.py`) |
| `round3b/deep_fa`, `deep_fi` | 120K and 250K prompts with `ATTN=fa` and `fi_global` |
| `round3b/k0`, `kw` | first runs with adaptive draft length and a drafter that runs only as wide as needed |
| `round3b/f1`, `f2`, `g1cal` | step-time calibration for `adaptk` |
| `round3b/g1_m4096`, `long1m_*`, `srank` | 1 GPU with 4,096-token chunks; `long1m` boot and 64K needle, 1M-token prompts with both attention settings; sampled drafts compared between the two GPUs |
| `round3b/c1`, `c2`, `c3` | `ATTN=fi_global` against `fa`, `mgfuse` on and off, step times per draft length |
| `round3b/s0`, `s0.4`, `s0.6`, `s1.0`, `samp` | sampled drafts: greedy against three sharpening factors on replayed agent turns |
| `round3b/k1` | adaptive draft length against fixed ones in one boot |
| `round3b/t_*` | short follow-up turns |
| `had8`, `had8_gemm` | INT8 prefill: KL per set of layers, our GEMM tile against vLLM's |
| `tiles` | tile searches (`search` output per shape and row range) and the check of the chosen table |
| `hostp7` | packed all-reduce: bit comparison and soak |
| `adaptk` | step tables, acceptance traces, first server runs |
| `combined/c3` | first server A/B of INT8 prefill against the published version |
| `profile/longdec_*` | prefill traces with fp16 and INT8 GEMMs |

## Published on 2026-12-20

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
