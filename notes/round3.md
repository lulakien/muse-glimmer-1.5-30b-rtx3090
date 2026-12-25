# Round 3 (2026-12-24/25): after issue 1

kats1123's report ([issue 1](https://github.com/lulakien/muse-glimmer-1.5-30b-rtx3090/issues/1)) started this round:
Hadamard-rotated INT8 prefill works where our W4A8 did not. `notes/had8.md` has that part. The rest came from asking
what else costs time in a coding agent's day: follow-up turns, several agents at once, idle agents, thinking and tool
calls with Meta's sampling. All numbers: 2x RTX 3090 at 280 W, raw data in `results/round3b`.

## Against the published version

Same benches, same evening (`results/round3b/r2_general`, `r2_agent`, `r2_onegpu` against `release`, `g1_speed`):

| | 2 GPUs: general / agent profile | now | 1 GPU | now |
|---|---|---|---|---|
| replay, 1 agent: thinking, tok/s | 169 / 157 | **207** | 115 | **146** |
| replay, 1 agent: tool calls, tok/s | 355 / 402 | **498** | 250 | **326** |
| standard turn, 1 agent, ms | 2,297 / 2,374 | **1,829** | 3,332 | **2,700** |
| standard turn, 3 agents, ms | 4,434 / 4,564 | **3,027** | 6,037 | **4,755** |
| turn after a 400 / 1,000 / 3,000-token answer, + 500 new, ms | 404 / 560 / 1,265 | **227 / 246 / 257** | | |
| 5 agents at 64K: follow-up turn, mean / longest, s | 27.3 / 92.9 | **10.0 / 16.4** | | |

## What a decode step costs now

Step time is a staircase in the number of token rows, n streams x (K + 1): humming pads the rows to multiples of 16
(8 below that). 4 streams with K = 3 (16 rows) take 18.0 ms, with K = 4 (20 rows) 24 ms. So only K + 1 = 4, 8, 12, 16
make sense, and which one depends on how many drafts are accepted right now.

- `adaptk` picks K every step: expected tokens per ms from the decayed acceptance of each request and a measured table.
  One boot, mode switched in between (`scripts/adaptk_ab.sh`, `results/round3b/k1/adaptab`), tok/s:

  | | 11 drafts, 7 with several streams | 7 / 3 | adaptive |
  |---|---|---|---|
  | 1 stream prose / code, greedy | 140 / 300 | 152 / 288 | **155 / 300** |
  | 1 stream prose / code, sampled | 137 / 250 | 146 / 224 | **150 / 304** |
  | 4 streams prose / code, greedy | 364 / 637 | **462** / 630 | 437 / **642** |
  | 4 streams prose / code, sampled | 327 / 573 | 412 / 557 | **425 / 633** |
  | agent replay, 1 agent, thinking / tool calls | 158 / 414 | **176** / 372 | 173 / **448** |
  | agent replay, 3 agents, each, thinking / tool calls | 100 / 190 | **120** / 147 | 104 / **202** |
  | geometric mean, 1 stream / several, vs 11/7 | 1.00 / 1.00 | 1.00 / 1.06 | **1.10 / 1.10** |

- The drafter used to run at full width (15) for every K. `MUSE_DRAFT_KWIDTH` captures one graph set per K:
  4 streams at K = 7: 27.9 -> 25.2 ms together with the items below.
- `hostp7`: the all-reduce of a decode step moved half-filled PCIe packets. Packing both directions: -6 us per call at
  8 rows, -20 us at 32 rows, 114 calls per step. Bit-exact.
- `tiles`: humming's tuning table for sm_86 is not tuned for this format. Timing 70-130 tiles per matrix shape and row
  range (`patches/tiles/sweep.py`, `results/tiles`) found a faster one in all 16 cases, with equal or less rounding error
  in 15 and at most 2.4% more in one:

  | GEMM (per GPU) | 8 rows | 16 rows | 32 rows | 48 rows |
  |---|---|---|---|---|
  | gate_up 19968 x 6656, us | 103 -> 85 | 120 -> 98 | 164 -> 117 | 160 -> 153 |
  | down 6656 x 9984 | 49 -> 48 | 56 -> 56 | 79 -> 78 | 92 -> 87 |
  | o 6656 x 2048 | 14.5 -> 11.3 | 16.5 -> 13.1 | 18.9 -> 17.4 | 26.5 -> 22.0 |
  | q/k/v + gate 4352 x 6656 | 23.7 -> 21.3 | 26.6 -> 24.1 | 36.0 -> 34.5 | 46.9 -> 44.5 |

  These are search timings. In a second check of the finished table (`results/tiles/verify_all.log`) gate_up gains less: 14 / 12 /
  14 / 0% at 8 / 16 / 32 / 48 rows, down 5-10%, the other two about as in the search.

  At 49-64 rows (4 streams with 15 drafts, 8 with 7) the check shows 8% on gate_up, 21-24% on down and 12-16% on the others, which takes those steps from 39.5 to
  36.4 ms (`f1`, `f2`). The output layer and fp16 prefill parts gain under 6% at best and keep humming's tiles.

  On the server the gain is smaller than the sum of these. Step ms with `ATTN=fa`, without -> with tiles (the second run
  also had sampled drafts on; `results/round3b/c2`, `f1`): 1 stream K = 3 / 7 / 11 / 15: 14.5 / 15.8 / 17.2 / 18.1 ->
  14.3 / 15.3 / 16.8 / 17.8; 4 streams 18.1 / 25.2 / 30.2 / 39.4 -> 17.7 / 23.0 / 29.9 / 39.5.
- `ATTN=fa` replaces `fi_global`. FlashInfer was needed on the global layers because FlashAttention re-reads the KV for
  every query head; `gqa_attn` does the packing itself since round 2, and without FlashInfer's per-step planning a step
  is 0.7-1.1 ms shorter at short context and equal at 64K, with a 9% larger KV pool. Prefill is 2% slower. Deeper it turns around
  (one `bench/long_probe.py` run each, `round3b/deep_*`, `long1m*`), so `long1m.sh` keeps `fi_global`:

  | depth | `fa`: cold, ms per step | `fi_global` |
  |---|---|---|
  | 120K | 33.4 s, **16.5** | 32.1 s, 17.8 |
  | 250K | 90.0 s, 23.0 | **85.8 s, 21.1** |
  | 1M | 874 s, 36.8 (160 tok/s) | **859 s, 23.3** (209 tok/s) |
- `mgfuse` (q/k/v and gate in one GEMM): -0.3 to -0.5 ms with several streams, nothing measurable with one.

## Follow-up turns

| 16K cached + new tokens | 256 | 512 | 768 | 1,000 | 1,500 | 3,000 | 8,000 |
|---|---|---|---|---|---|---|---|
| published version, ms | 124 | 234 | 335 | 429 | 502 | 1,076 | 2,585 |
| + INT8 prefill from 1,024 tokens on, 4,096-token chunks | 147 | 263 | 346 | 439 | 416 | 763 | 1,917 |
| overlap from 256 tokens on (`MUSE_POV_MIN_TOKENS`), our INT8 tile | 129 | 188 | 265 | 340 | 399 | 724 | 1,818 |
| INT8 from 768 tokens on (`MUSE_HAD8_MIN_TOKENS`, was 1,024; `release`) | 129 | 187 | **232** | **290** | 402 | 729 | 1,830 |

- Two overlap parts of whole 128-row blocks instead of three, from 129 rows on, and INT8 from 512 (`shortturn.txt`): 256 / 320 / 512 /
  640 / 1,024 / 3,000 new tokens 128 / 171 / 186 / 225 / 287 / 723 -> 100 / 123 / 165 / 198 / 277 / 699 ms (server side, 2 GPUs). Steps of
  129-256 rows used to run in CUDA graphs, where the all-reduce cannot use the copy engines. The table above is from before this.
- `keepans`: vLLM kept window KV only at prompt ends, so each turn prefilled the previous answer again. Exact-token
  turns (`bench/turn_cache.py ids`), answer / new tokens: 400/500 322 -> 239 ms, 1,000/500 448 -> 266, 1,000/1,500
  683 -> 477, 3,000/500 949 -> 265. Draft acceptance is not lower after such a hit.
- `segtok`: tokenizing a 65K chat prompt took 139 ms on every turn, now 14 ms.
- `/v1/messages` clients (Claude Code) lost the whole prefix cache with every inline system reminder: vLLM's boot probe
  cannot parse the `{% generation %}` tag in Meta's chat template and falls back to folding all system messages into the
  first one. `launch/serve.sh` now serves the same template without the two tag lines.

## Several agents

Five agents, each a cold 64K start 3 s apart, then 4 turns with an 8K-token tool result and a 256-token answer
(`bench/multi_agent.py`):

| | vLLM's scheduler (with INT8 prefill) | `prefillsched`, 8 steps | **16 steps** |
|---|---|---|---|
| follow-up turn, mean / longest | 19.3 / 55.8 s | 13.8 / 30.3 s | **9.6 / 14.9 s** |
| decode per agent in follow-ups, slowest / median | 7 / 23 tok/s | 22 / 41 | **38 / 60** |
| time to first token of a follow-up, median / longest | 5.0 / 22.6 s | 5.9 / 20.2 | 5.5 / 11.0 |
| cold 64K start, first ... last agent | 17 ... 77 s | 16 ... 112 | 16 ... 124 |
| whole run | 146 s | 158 s | 159 s |

The columns are three builds of the same night (`had8/final5`, `round3b/k1`, `round3b/k0`), so a small part of the difference is
not the scheduler: the first one lacks `hostp7`, `mgfuse` and `adaptk`, and only the middle one has `keepans`.

The price is the last cold start. vLLM has an interval of its own for this, but ignores it while any request waits, which
with several agents is most of the time (`prefill_capacity_bound` in its scheduler).

One agent that waits while four others work (120 short turns at 64K, `bench/turn_cache.py idle`): before `keepans` its
whole context was gone, 16.1 s to reload; now 64,000 of 64,577 tokens are still cached, 0.30 s.

## Thinking text at temperature 1: sampled drafts

Meta's default is temperature 1.0. vLLM's DFlash-2 proposes its most likely token, which the target then accepts only with
that one token's probability; thinking text got 2.97 tokens per step. With `DRAFT_SAMPLE=block` the drafter samples from
its top-16 distribution and the target verifies the draft as a block (Sun et al. 2024, arXiv 2403.10444): the output
distribution is exactly the target's, whatever the drafter proposes. `patches/sampdraft` also sharpens the drafter's
distribution (its scores are divided by a scale below 1).

Replayed agent turns, 11/7 drafts, 3 passes per setting (`results/round3b/s*`, 90% ranges in `samp`):

| scale | thinking, tokens per step | tok/s | tool calls, tokens per step | tok/s | standard turn |
|---|---|---|---|---|---|
| greedy drafts | 2.97 | 164 | 7.95 | 440 | 2,221 ms |
| 0.4 | 3.38 (+14%) | 188 | 7.71 (-3%) | 428 | 2,028 |
| 0.6 (used) | 3.71 (+25%) | 206 | 8.27 (+4%) | 460 | 1,857 |
| 1.0 | 3.56 (+20%) | 197 | 8.22 (+3%) | 454 | |

0.6 is not shown to be better than 1.0: its lead in tokens per step is 4% with a 90% range of -3% to +13%. kats1123 measured the
opposite on the NVFP4 drafter (issue 1: 165 tok/s unsharpened, 158 at 0.6). Sampling at all is worth 20% [11, 29] at scale 1.0.

These runs still had the NaN bug of the next section; a rerun after the fix gives the same speed (`round3b/nanfix`: thinking 207
tok/s, tool calls 491, standard turn 1,837 ms).

The step does not get longer. Three agents at once: thinking 104 -> 124 tok/s each. Exactness: `test_exact.py` runs vLLM's
own sampler and verifier, 1M requests per case, chi-square against the target distribution (and detects a deliberately
wrong scale); both GPUs drew identical drafts in 2,160 steps. The KV pool is 0.8% smaller (stored draft scores).

## Wrong tokens in sampled output (found by DeepSWE, fixed)

The first DeepSWE tasks showed broken tool calls: `</atem:invoke lin lin`. Token 15360 (` lin`) came out where the target gives
it probability 0, up to 1 in 100 tokens on agent text with several streams at temperature 1.

- Cause: the drafter's MLP convolution multiplies outputs of ~3,000 by coefficients of ~70. In fp16 that overflows (layers 0 and 4,
  ~1.5% of the steps), the hidden state becomes NaN, and so do the draft scores. vLLM's block verifier accepts a NaN draft,
  because every comparison with NaN is false. Greedy drafts are compared by token id, so there a NaN only cost a rejected draft.
- Why no check saw it: every exactness check was greedy, and `test_exact.py` feeds the verifier finite scores.
- Fix: the drafter's residual stream runs at 1/16 (`MUSE_DRAFT_RESID_DIV`); RMSNorm divides that out again. As a second line of
  defence, a step with a non-finite score is drawn uniformly from its candidates, which the verifier handles correctly.
- Check: 27,642 sampled tokens scored by the model itself, 0 impossible (`tests/impossible_tokens.py`, new); no NaN in 232 drafter
  steps (3-4 before); greedy still 6/8.
- The version published on 2026-12-20 uses greedy drafts and never had wrong tokens. bf16 does not overflow here.

## One GPU

`launch/onegpu.sh` now runs the same overlays without the all-reduce ones. `pov` works in one part there, only to carry the
INT8 MLP. `results/round3b/g1_speed`, `g1_quality`; published version: `combined/c2/g1_cand` and `round3b/r2_onegpu`.

| | published | now |
|---|---|---|
| cold 16K / 64K | 9.0 / 39.1 s | 6.5 / 29.3 s |
| 4 streams, prose / code, greedy | 251 / 420 tok/s | 314 / 467 tok/s |
| 1 stream, prose / code, greedy | 103 / 191 tok/s | 98 / 203 tok/s |
| KV pool | 266K tokens | 342K |
| longest context | 196K | 262K, needles 3/3 at 250K (cold 167 s) |

- The pool grew because `ATTN=fa` needs less and `--max-logprobs 0` frees the ~1 GiB vLLM keeps for a prompt-logprobs request.
  Benches that read logprobs need `VLLM_EXTRA= MAXLEN=196608` (the pool is 261K tokens then).
- Step times per draft length (3 / 7 / 11 / 15), 1 stream: 22.7 / 23.1 / 25.3 / 26.3 ms; 4 streams 26.9 / 33.6 / 39.9 / 55.4 ms.
- Measured tiles for the 1-GPU shapes: up to -31% (down, 9 rows), none for gate_up up to 8 rows.
- 4,096-token chunks: 2-4% faster prefill, KV pool -14%, each chunk blocks others twice as long. Not used.
- Quality: KL +0.19e-3 [-0.27, +0.71] against fp16 prefill (the 2-GPU run with 4,096-token chunks; there is no 1-GPU fp16 run), NLL 0.9408, tool calls pass, greedy 5/8 identical to the published 1-GPU profile.

## Bugs found on the way

- `prefillsched` could hold a long prefill for a shorter one when the KV pool had no room for both: the long one was preempted
  later and started again from token 0 (possible on one GPU). It now checks first (`test_prefillsched.py`, vLLM's real scheduler).
- `prefillsched` read a step filled by another prefill as "nothing could be admitted" and stopped reordering for 64 steps; it
  also looked at the first 8 waiting requests only. With 12 clients about a quarter of the prefill chunks went to the wrong prompt
  (simulated; found with `tests/stress.py`). Five agents hardly notice: follow-up mean 10.0 -> 9.9 s (`release_sched`).
- One waiting JSON-schema request switched the "shortest first" order off for everyone.
- `keepans` gave a new chat the date of an older chat that began with the same message.
- `draftopt`'s K/V GEMM dropped the per-layer scales of NVFP4 drafters (issue 1: acceptance 0.4%). It now switches itself off
  there; untested on NVFP4, since we only have the INT4 drafter.

## Final check

`results/round3b/release` (2 GPUs): greedy 6/8 identical to the published version, at both splits the old and new token are within 0.03
logprob; NLL 0.9408; logprobs against the bf16 server 0.0083 mean difference, top-1 99.6%; KL +0.74e-3 or +0.4%
(`kl_report.md`); needles 3/3 at 16K, 64K and 128K; tool calls pass; packed all-reduce 7.3M calls per GPU without a wrong value
(`results/hostp7/soak_long.txt`). `long1m`: KV pool 1.68M tokens, needles 3/3 at 1M (cold 859 s).
`tests/stress.py` mixes JSON schema, tool calls, `n = 2`, penalties, logprobs, stop strings, growing chats, `/v1/messages` and
streams cut off at a random moment, 12 clients at once (`round3b/stress`): 594 of 594 requests right on 2 GPUs in 8 minutes, 211 of
211 on one GPU in 10 (prompts up to 235K tokens, logprobs left out: `onegpu.sh` refuses them), queue and KV pool empty at the end.
Two more runs on 2 GPUs with a smaller pool: 296K tokens, 430 of 430; 65K tokens with forced answers of 1,500-6,000 tokens, 221 of
221 with the pool full and one preemption (vLLM admits a request only when its whole prompt fits, so preemptions are rare).

## Lost status lines and string arguments (2026-12-25, found in the DeepSWE run)

- vLLM's `muse_glimmer` parsers drop `to=commentary` messages. In 513 re-rendered DeepSWE replies about 28% came back 20-40
  tokens shorter than generated; raw output from the live server shows the missing part is the status line before the tool call.
- The next prompt then differs from the cached tokens at that line, so the tool call after it is prefilled again (up to 15.8K
  tokens). Keeping the line would have saved 9% of all prefilled tokens in 4,140 real follow-up turns (calculated from the log).
- The same compatibility mode JSON-decodes every tool argument: a file content of `{"a": 1}` reaches the client as an object.
- Fix: `patches/keepmsg`. On CPU: 13 cases x 4 delivery modes survive the round trip, stock fails exactly the known ones, and
  4,298 real replies parse the same as before. Not yet run on a live server.
- The DeepSWE run `full1` used the stock behaviour, so the model did not see its own earlier status lines.

## Last changes (2026-12-25, evening)

Raw output: `results/round3c/tests`.

- **Short turns** (`pov`, `gqa_attn`, `hostp7`): steps of 129-228 tokens now use the copy engines, short prefills use the GQA-packed
  attention (FlashAttention re-reads the whole KV for every query head), and the last layer computes only the row it needs. Time to
  first token, 2 GPUs, before -> after:

  | new tokens | 24 | 64 | 128 | 192 | 256 |
  |---|---|---|---|---|---|
  | 16K cached, ms | 31 -> 27 | 43 -> 40 | 76 -> 67 | 109 -> 79 | 102 -> 97 |
  | 131K cached, ms | 81 -> 42 | 92 -> 60 | 127 -> 99 | 198 -> 121 | 189 -> 148 |

  Next-token distributions stay inside the noise of repeating the same server (`bench/turn_ref.py`, 234 turns). One GPU: only up to 64
  tokens (`MUSE_GQA_QMAX=64`), above that FlashAttention is as fast.
- **Chunks of 3,840 tokens** instead of 4,096: cold 16K / 64K / 131K 3.63 / 16.1 / 37.2 -> 3.55 / 15.9 / 36.9 s, KV pool +1.7%.
- **Cache steps of 128 tokens** instead of 256 (`BLOCK_SIZE=32`): no cost in speed or pool size; saves about 64 tokens per turn.
- **Verifier fix** (`sampdraft`): when the target has one possible token left and rounding makes the residual empty, vLLM returned an
  arbitrary token. The test fails on stock vLLM and passes here; 0 impossible tokens in 24,913 on the live server.
- **`keepmsg` on a live server:** the status line comes back in 20 of 20 replies (chat and messages API, streamed and not).
- **Not adopted:** the activation, the quantization or the weight expansion fused into other kernels: together 1.9-2.4% of the MLP time at
  1,024-2,048 rows, slower at 512.
- **Repeatability.** The same prompt gives slightly different logprobs from run to run once it has about 1,000 tokens. It happens with
  `MUSE_PREFILL_OVERLAP=0` too, so `pov` and `had8` do not cause it (the other overlays were still on); order-dependent sums in the prefill GEMMs are the likely cause, not
  confirmed. With INT8 the spread is up to ten times larger, because a tiny difference moves values to another INT8 step. Compared
  directly: KL(fp16 || INT8 prefill) 0.0002 at 1,500 tokens and 0.0009 at 6,000, the same top token in 80 of 80 prompts, KL between
  two runs of one server 0.0001.

## DeepSWE v1.1 (2026-12-25)

All 113 tasks once, `mini-swe-agent` 2.4.6, effort xhigh, temperature 1, top_p 0.95, top_k 64, 512K context, four tasks at a time:
**79 solved, 33 failed, 1 without a grade** (checker timeout, counted as unsolved) = 69.9%. Meta: 74.1, average of four passes.
7 h 29 min, 9,974 requests, none failed, 6.9M output tokens, 258 tok/s over the whole run including pauses. Median turn: 782 new
tokens on a 112K prompt. The run-to-run spread is not measured, so one pass cannot say whether the gap is real.
