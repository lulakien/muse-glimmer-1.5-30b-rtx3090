# Muse Glimmer 1.5 30B on 2x RTX 3090: decisions log

## 2026-12-19: checkpoint and quant format

Model: `meta-models/Muse-Glimmer-1.5-30B` (Apache-2.0, dense 30B + 1.8B ViT, 52 layers, hidden 6656, GQA 32/2,
head 128, SWA-2048 on 39 layers + 13 global NoPE layers (3, 7, ..., 51), vocab 202,048, 1M context).
Pinned revisions (scripts/fetch.sh):
- BF16 `4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa` (59.6 GB, reference only)
- INT4 `a40eef960bfbb0afd41ced4ba1fc168f46d968bf` (16.0 GB, QAD-trained INT4w/INT8a)
- INT4-assistant (DFlash-2 drafter, 5 layers, QAT W4A16) `1966a87abdb368b106ae19d1382667ecf6d0b928`

**Decision: serve Meta's QAD-trained INT4 codes, do not make our own RTN/GPTQ INT4 from BF16** (this is the main
difference from the Qwen4 recipe). Meta's guide: re-quantizing dequantized weights at a smaller group size costs
+3.1-3.7% perplexity; the INT4 repo has the exact trained codes (asym uint4, gs256, fp16 scale, fp16 fractional
offset; dequant `(q + off) * s`).

**Format: vLLM `humming` W4A16** (in the pinned qwen4 image, humming-kernels 0.1.20). Conversion is lossless:
- Meta's `weight_packed` uint8 [N, K/2] viewed as int32 [N, K/8] is humming's nibble order (tests/nibble_order.py);
- scales unchanged; humming dequant is `(q - zp) * s`, so `zero_point = -offset` (exact sign flip);
- embed_tokens and lm_head dequantized to BF16 (vLLM's embedding has no quantized path; humming skips lm_head).

The pinned image already has `muse_glimmer.py` (gated attention, sandwich norms, qk scale, output multiplier +
softcap, video), the `muse_glimmer` tool/reasoning parsers and `DFlash2DraftModel` (qwen3_dflash2: grouped conv +
candidate selector). Missing vs upstream PR #75696: vision `use_ij_pos_encoding` (only matters for images).

## Layer microbench (tests/humming_layer_bench.py, one 3090, synthetic weights in Meta's format)

| | A bf16, fp zp | B fp16, fp zp | C bf16, int zp + frac correction | C8 int8 act |
|---|---|---|---|---|
| rel err vs exact dequant (bf16 GEMM floor 2.1e-3) | 9.4e-3 | **1.7e-3** | 4.1e-3 | 1.1e-2 vs int8-x ref |
| 19968x6656, M=1 (us) | 81 (820 GB/s) | 82 | 101 | 106 |
| 19968x6656, M=8192 (ms) | 19.0 | 19.1 | 25.1 | 19.3 |

- A loses precision because the kernel computes `q - zp` in bf16 (8 bits mantissa at magnitude 8-16).
- B (fp16 activations) is at the GEMM noise floor and as fast as A -> preferred if the model is fp16-safe.
- Humming's int8 (W4A8) path is not faster than bf16 on sm_86 at prefill shapes -> no W4A8 for now.
- Decode GEMMs run near the bandwidth roofline; cuBLAS bf16 for reference is 309 us at M=1.

## 2026-12-19 afternoon: first boot and round 1 (server measurements, 2x3090, TP2, PCIe)

- Boot 60-75 s; weights 8.86 GiB/GPU (9.95 with the drafter); BF16 KV pool 1.52M tokens (1.06M with the drafter)
  at util 0.92 and 131K max-model-len.
- The Rust frontend has no `muse_glimmer` tool/reasoning profile (only `muse`, which lacks Glimmer's compat
  behaviour) -> `RUST_FE=0` (Python frontend) by default.
- **fp16 vs bf16** (same checkpoint): NLL 0.9408 vs 0.9419 (bench/nll.py), logprob set 0.4578 vs 0.4581, mean
  |dlogprob| 0.007, top-1 agreement 99.6%, same speed. fp16 adopted (matches the layer bench: exact fp16 scales and
  offsets). Watch: long-context needles for fp16 overflow.
- No-spec decode 68 tok/s (14.7 ms/token).
- DFlash-2 (Meta's INT4 assistant, humming W4A16), 1-stream decode_ab, greedy prose/code tok/s (accept len):

| config | k | prose | code | step ms |
|---|---|---|---|---|
| stock | 15 | 98 (2.46) | 211 (5.40) | 25 |
| stock | 11 | 98 (2.39) | 204 (5.00) | 24.4 |
| stock | 7 | 118 (2.47) | 213 (4.52) | 21.0 |
| + hostar_ce, hostll | 7 | 127 (2.45) | 235 (4.54) | 19.3 |
| + hostll LL cap 128 KB | 7 | 115 | 226 | 20.2 (worse, dropped) |
| + INT4 lm_head (lmhead4) | 7 | **140** (2.38) | 250 (4.27) | 17.1 |
| + INT4 lm_head | 5 | 135 (2.23) | 245 (4.03) | 16.5 |
| + INT4 lm_head | 10 | 126 (2.32) | **283** (5.22) | 18.4 |

- `lmhead4` overlay: humming quant method accepts ParallelLMHead when the checkpoint sets
  `lm_head_quantized: true` (quant/make_lmhead4.py keeps Meta's packed INT4 lm_head, hard-links the rest). NLL
  0.9410 (vs 0.9408 BF16 head): free and closer to the trained model (Meta trained lm_head INT4).
- Profile at k=7 + lmhead4 (results/profile/decode_df7_lmh4_rank0.md), per step: humming 11.5 ms (~82% of the
  microbench bandwidth; small q/k/v/gate/o GEMMs only ~500 GB/s), host all-reduce 3.0 ms (114 x 26 us), norms
  1.4 ms, attention 0.85 ms.
- Profiles: launch/general.sh (k=7), launch/agent.sh (k=10).

## 2026-12-19 night: round 2 (audit follow-ups), tested together once

Scope cut (owner): W4A16 only, no serial per-change A/B -> all subagent overlays booted together once
(scripts/combined.sh, results/combined/c1), bisected only where a gate failed (scripts/bisect_al.sh -> b1, b2),
then a final same-window gate run (results/combined/c2).
- c1 (all on: hostar2+prefetch, gqa_attn, fi_nosync, draftopt): quality gates pass (NLL 0.9408, lp vs bf16 0.0070 /
  99.6%, needles 3/3 to 128K, tools PASS), step at 16K 19.7 -> 16.6 ms, BUT long-context AL ~6 -> ~4 and greedy only
  2/8 identical.
- b1: `fi_nosync` alone causes the greedy divergence (off -> 8/8 identical, mean abs dlp 0.0006; on -> single-token
  dlp up to 0.58) -> **rejected** (quality first; gain only 3-5%). `draftopt` causes the AL drop.
- b2: `MUSE_DRAFT_VOCAB` (draft lm_head over the 64K most frequent ids) is the culprit (agent_stream copies rare
  identifiers from the context; the drafter can no longer propose them) -> **off**. CTXKV / FC_TP / SKIP_PAD keep AL and
  greedy 8/8 -> kept. L2 prefetch (hostar2 + MUSE_HOSTPF) ~0.1 ms/step = noise -> not adopted.
- c2 final (gqa_attn + draftopt CTXKV/FC_TP/SKIP_PAD) vs round-1+pov default: TP2 greedy 8/8 identical, 4K/16K greedy
  no divergence (max abs dlp 0.016), NLL 0.9409, needles 3/3 16K/64K/128K, tools PASS; step at 16K 19.5 -> 17.3 ms,
  warm decode 16K 275-289 -> 311-340, 64K 258-287 -> 290-323, 131K 286 -> 306. 1 GPU: greedy 6/8 (2 splits at exact
  near-ties, -1.217 vs -1.213), step 26.6 -> 24.5 ms. Adopted in general/agent/long1m/onegpu.
- pov round 2: ceAR chunking above the cap (bit-identical, env); MNBT 8192 rejected (KV pool -31%, 3.7 s stalls).
- FP8 KV: not pursued (2-GPU pool 1.5M already fits 1M context; owner agreed).
- W4A8 prefill: tested on request after the final run (scripts/w4a8_hold.sh, scripts/kl_hold.sh). First BF16
  reference boot died (log lost; likely memory with OFF=3,1) -> kl_hold.sh retries with logs kept, then OFF=2,1.
- Agent (k=10) and long1m profile smoke with the new overlays (results/combined/smoke): agent greedy 8/8, warm decode
  16K/64K 334-380/341, KV 1.46M; long1m greedy 7/8 (same exact near-tie as 1 GPU), KV 1.72M, needles 3/3 at 64K.
- BF16 KL reference built (scripts/kl_hold.sh; OFF=3,1 failed: 2.05 GiB KV < needed; OFF=2,1 worked, 304 s for 294K
  tokens, host MemAvailable dipped to ~1 GiB). Default W4A16: KL 0.196 overall, code 0.051, gen 0.033; top-1 87.4%
  (98.7% where BF16 top-1 prob >= 0.9). INT4 perplexity cost on public text +0.9-5%.
- **W4A8 rejected**: cold TTFT +31-33% (slower) and KL +6% (+20% code / generated). Decode untouched. Opt-in only.
- 1M on long1m (results/long1m_probe, 2026-12-20): 999,700-token needle prompt 3/3, cold prefill 971 s (1,030 tok/s),
  warm follow-up 1.6 s TTFT (999,680 prefix hits), decode at 1M depth 196 tok/s, AL 5.1. GPU memory 21.8 GiB/GPU.
- Concurrent agents (results/multi64, agent profile): 1 agent: cold 64K 22 s, +8K turns 3.4-3.7 s TTFT, decode
  182-314. 5 agents: cold 64K prefills serialize (TTFT 23/42/62/81/101 s), follow-ups median 6.2 s TTFT, decode per
  agent 11-40 tok/s (median 19) — prefill-bound (2,048-token chunks ~0.7 s at 64K+ stall the others' decode), KV peak
  35%, needles 3/3 for all. Harness bug in that run: preemption/waiting gauges summed _created + histogram series
  (fixed: exact metric names). Possible lever not tried: smaller MNBT for smoother decode under concurrency.

## 2026-12-24/25: round 3 (issue 1)

- **INT8 prefill adopted** after a Hadamard rotation (`had8`), MLP projections only: KL +0.4%, cold 64K 22.6 -> 17.8 s by itself, 15.9 s with 4,096-token chunks and the later changes. The other
  projections would save 5% more prefill time for several times the KL (notes/had8.md). This is the first default that is
  measurably further from BF16 than plain W4A16, so its cost stands in the README.
- **INT8 from 768 tokens per step** (was 1,024): 1,000-token turns 340 -> 288 ms. At 512 tokens there is no gain.
- **Two overlap parts, INT8 from 512 tokens, CUDA graphs up to 128 rows** (2 GPUs, 2026-12-25): follow-up turns of 256-1,000 tokens 4-28% faster,
  cold prefill unchanged. KL not measured again yet for the lower INT8 threshold.
- **MNBT 4096** on 2 GPUs (rejected in round 2 at 8192): -8% prefill time, `prefillsched` takes away its cost for other agents.
- **ATTN=fa** instead of `fi_global`: `gqa_attn` made FlashInfer unnecessary; -0.7 to -1.1 ms per step at short context. Not on `long1m`: from ~200K tokens on FlashInfer is faster (1M: 23 against 37 ms).
- **`mgfuse` adopted** (qkv + gate in one GEMM), its norm and rope fusions stay off.
- **Draft length per step** (`adaptk`), so `general` and `agent` are one profile now.
- **Sampled drafts** (`sampdraft`), sharpened by 0.6: the verifier is exact for finite scores (1M requests per case). 0.6 against 1.0 is
  within noise. fp16 overflow in the drafter broke the exactness until `MUSE_DRAFT_RESID_DIV` (notes/round3.md).
- **16 decode steps per prefill chunk** (`prefillsched`): the slowest of 5 agents decodes at 36 instead of 14 tok/s; the last cold
  start waits longer (121 s, was 101 s).
- **Date in the system prompt pinned per conversation** (`keepans`), today's date for every new chat.
- Rejected: part sizes other than 3 equal ones, extra decay settings for `adaptk`, 4-stage and 256-wide INT8 tiles, measured
  tiles for lm_head and fp16 prefill (under 6%).
