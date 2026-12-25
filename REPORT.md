# Muse Glimmer 1.5 30B on RTX 3090 (1 or 2 GPUs): report (rounds 1 to 3, last update 2026-12-25)

Workspace `~/ai/muse-glimmer-3090`. Box: 2x RTX 3090 (sm_86, PCIe gen4 x8, no NVLink/P2P), gpu-unlock loaded,
Ryzen 7 9700X, 59 GB RAM. Server container `muse-glimmer` on `127.0.0.1:8030` (1-GPU: `muse-glimmer-1gpu` on
:8031). Engine: the pinned Qwen4 image `vllm/vllm-openai@sha256:63a160da...` (already contains `muse_glimmer.py`,
the Glimmer tool/reasoning parsers, DFlash2 and humming-kernels 0.1.20); everything else is read-only overlays.

## 0. Round 3 (2026-12-24/25)

Started by [issue 1](https://github.com/lulakien/muse-glimmer-1.5-30b-rtx3090/issues/1): kats1123 showed that INT8 prefill
works on this model if weights and activations are Hadamard-rotated first. Measurements, tables and what did not work:
[notes/round3.md](notes/round3.md); INT8 prefill: [notes/had8.md](notes/had8.md). In short, on 2 GPUs at 280 W:

| what | before | now | how |
|---|---|---|---|
| cold 16K / 64K / 131K | 5.2 / 22.6 / 50.8 s | 3.6 / 15.9 / 37.4 s | INT8 MLP GEMMs in prefill (`had8`), 4,096-token chunks |
| 16K cached + 1,000 new tokens | 429 ms | 290 ms | overlap from 256 tokens and INT8 from 768 tokens per step on |
| turn after a 1,000-token answer | 560 ms | 246 ms | the answer's KV is reused (`keepans`), + 500 new tokens |
| decode step, 1 stream, 11 drafts | 18.9 ms (10 drafts, replay) | 16.6 ms | packed all-reduce packets (`hostp7`), measured GEMM tiles (`tiles`), FlashAttention everywhere |
| thinking at temperature 1, agent replay | 169 tok/s | 207 tok/s | sampled, sharpened drafts with block verification (`sampdraft`) |
| 5 agents, follow-up turn, mean / longest | 27.3 / 92.9 s | 10.0 / 16.4 s | `prefillsched`, INT8 prefill |

Quality: KL against BF16 rises by 0.4% (195.9 -> 196.7 x 1e-3) from the INT8 MLP in prefill; everything else changes
rounding or scheduling only. NLL 0.9408, needles 3/3 to 128K, tool calls pass, greedy text identical on 6 of 8 prompts, the two splits are ties.

Changed on 2026-12-25 and measured again (`results/round3c`, the README numbers; the table above is from the day before): prefill overlap in two parts from 129 tokens on and INT8 from 512
(16K cached + 256 / 512 / 1,024 new tokens: 128 / 186 / 287 -> 100 / 165 / 277 ms, server side), a
fix for wrong tokens in sampled output (fp16 overflow in the drafter, never in a published version), and `keepmsg` for status
lines and string arguments that vLLM's parsers lose. Final quality run: KL +0.5% against fp16 prefill (195.9 -> 197.0 x 1e-3), NLL
0.9409, needles 3/3 at 16K / 64K / 128K (2 GPUs), 250K (1 GPU) and 1M, tool calls pass, greedy text identical on 5 of 8 prompts. Details in [notes/round3.md](notes/round3.md).

Sections 1 to 6 below describe rounds 1 and 2. They still hold where round 3 does not say otherwise; the numbers in their
tables are the old profiles'.

## TL;DR of rounds 1 and 2

Profiles of 2026-12-20 (round 2, `results/combined/c2`, same-window A/B vs the round-1 + pov default):

| | stock vLLM (W4A16, no spec) | **`launch/general.sh`** (k=7) | `launch/onegpu.sh` (1 GPU, k=7) |
|---|---|---|---|
| decode 1 stream greedy, prose / code (tok/s) | 68 / 68 | 144 / 269 | 103 / 191 |
| decode 1 stream sampled, prose / code | 68 / 68 | 134 / 258 | 100 / 203 |
| 4 streams aggregate greedy, prose / code | | 312 / 540 | 251 / 420 |
| warm agent-turn decode after 16K / 64K / 131K | | **311-340 / 290-323 / 306** (was 275-289 / 258-287 / 286) | 226-241 / 202 / - (was 202-221 / 186-199) |
| decode step at 16K context | | 17.3 ms (was 19.5) | 24.5 ms (was 26.6) |
| cold TTFT 16K / 64K / 128K (s) | | 5.2 / 22.6 / 49.8 | 9.0 / 39.1 / - |
| warm agent-turn TTFT 16K / 64K / 131K (s) | | 0.27 / 0.32 / 0.37 | 0.35 / 0.45 / - |
| needles | | 3/3 at 16K / 64K / 128K (250K in round 1) | 3/3 at 16K / 64K |
| NLL, 6 fixed texts (840 tokens) | 0.9419 (bf16) | 0.9409 | 0.9409 |
| prompt logprobs vs the bf16 server (3,916 tok) | | mean abs diff 0.0070, top-1 99.6% | 0.0070, 99.6% |
| greedy vs round-1 default, 8 short / 4K+16K ctx | | 8/8 identical / no divergence (max abs dlp 0.016) | 6/8 (2 splits at exact near-ties) / no divergence |
| tool-call stream/non-stream parity | pass | pass | pass |
| KV pool (tokens, fp16 KV) | 1.52M (no drafter) | 1.50M (util 0.94) | 266K (util 0.95) -> 196K max len |

`agent.sh` = general with k=10 (results/final_agent: prose/code greedy 134/271, 4-stream 271/477, warm agent-turn
decode after 16K / 64K / 131K 327-377 / 290-338 / 335 tok/s at AL 6-7; greedy 8/8 identical to k=7; KV 1.46M), `long1m.sh` = general with MAXLEN 1M (KV 1.72M): a 999,700-token needle prompt was answered 3/3 after a 971 s cold
prefill (~1,030 tok/s); the next turn hit 999,680 cached tokens, 1.6 s to first token, decode at 1M depth 196 tok/s
(AL 5.1), coherent code (results/long1m_probe).
Agent-stream decode is code-like output, so its acceptance length is high (5-6). Single-stream DFlash numbers move
±10-15% from run to run with acceptance (sampled runs more: code 4-stream sampled measured 446-543 for the same
per-step time). Round-1 suite tables (`results/{general,agent}_r1b`, before INT4 embedding / pov / round 2):
agent stream short / 16K / 64K / 131K / 262K 347 / 335 / 310 / 300 / 245 (general), cold TTFT 262K 148 s,
needles 3/3 at 250K.

## 1. Checkpoint decision: Meta's QAD INT4, not our own quant

`meta-models/Muse-Glimmer-1.5-30B` is a dense 30B (52 layers, hidden 6656, GQA 32/2, head 128, 39 SWA-2048 layers
with RoPE + 13 global NoPE layers, vocab 202,048, 1M context) plus a 1.8B ViT. Meta ships two quantization-aware
distilled 4-bit variants. The INT4 one (`-INT4@a40eef9`) is asymmetric uint4, group 256, fp16 scale + fp16
fractional zero point, trained for INT8 activations, covering every linear **including embed_tokens and
lm_head**. Meta's guide says re-quantizing from dequantized weights at smaller groups costs +3.1-3.7% perplexity.
So unlike the Qwen4 recipe (our own RTN INT4 from BF16) we serve **Meta's exact trained codes**.

`quant/convert_humming.py` converts them losslessly to vLLM's `humming` W4A16 format:
- Meta's `weight_packed` uint8 [N, K/2] viewed as int32 [N, K/8] is exactly humming's nibble order
  (`tests/nibble_order.py`), so the codes are not repacked;
- scales unchanged; humming dequantizes `(q - zp) * s`, so `zero_point = -offset` (sign flip, exact);
- `quant/make_lmhead4.py --embed` keeps lm_head and the embedding table as packed INT4 too (overlays `lmhead4`,
  `embed4`); `tests/verify_conversion.py` checks codes/scales/offsets bit for bit (0 mismatches).
- The DFlash-2 drafter (`-INT4-assistant@1966a87`, QAT W4A16, 5 layers, shares the target's embedding and
  lm_head) is converted the same way.

## 2. fp16, not bf16

Humming applies an fp zero point with bf16 arithmetic in-kernel (`q - zp` rounded to 8 mantissa bits). Layer
bench (`tests/humming_layer_bench.py`, rel. error vs an fp32 GEMM on exactly dequantized weights; bf16 GEMM floor
2.1e-3): bf16 9.4e-3, **fp16 1.7e-3**, at the same speed (decode GEMMs ~820 GB/s, prefill ~112 TFLOPS). End to
end, fp16 vs bf16: NLL 0.9408 vs 0.9419, mean |Δlogprob| 0.007, top-1 99.6%. Needles at 250K stay 3/3 in fp16
(no overflow seen). An integer zero point + exact fractional correction (4.1e-3) and humming's INT8-activation
path (not faster than fp16 on sm_86 at prefill shapes) were measured and not adopted.

## 3. What was added on top of stock (each measured; 1-stream decode_ab, greedy)

| step | k | prose | code | step ms | notes |
|---|---|---|---|---|---|
| no spec | | 68 | 68 | 14.7 | |
| DFlash-2 (Meta's INT4 drafter) | 15 | 98 | 211 | 25.0 | Meta's suggested k |
| | 7 | 118 | 213 | 21.0 | |
| + `hostar_ce`, `hostll` (Qwen4's host/copy-engine all-reduce) | 7 | 127 | 235 | 19.3 | NCCL ~46 us -> ~26 us per all-reduce |
| + `lmhead4` (INT4 lm_head, Meta's trained codes) | 7 | **140** | 250 | 17.1 | 3 x 1 ms bf16 head GEMMs -> ~0.35 ms each; NLL unchanged |
| + `lmhead4` | 10 | 126 | **283** | 18.4 | agent profile |
| + `ATTN=fi_global` (FlashInfer on the 13 global layers) | 7 | 138 | 253 | 17.4 | short context ~unchanged |

**Long-context decode.** FlashAttention-2 does not pack GQA for multi-token queries (spec verify), so each of the
16 query heads re-reads the KV: at 128K, attention was 73% of the step (3.3 ms per global layer, ~20 GB/s).
FlashInfer on the 13 global layers (`backend_per_kind`) fixes it: decode at 128K **92 -> 206 tok/s** with prefill
unchanged; Triton attention also fixed decode (157) but slowed the 128K prefill 62 -> 93 s; FlashInfer everywhere
cost +1.1 ms/step at short context.

**INT4 embedding** (`embed4`): the BF16 table was 2.7 GB/GPU-pair; Meta trained it INT4. Dequantizing only the
looked-up rows is exact, NLL unchanged (0.9408-0.9409), and frees ~1 GB/GPU on TP2 (KV pool 1.06M -> 1.50M tokens
with the drafter) and ~2 GB on one GPU (where it is what makes the 1-GPU profile fit).

Rejected: hostll low-latency cap raised to 128 KB (worse, 20.2 vs 19.3 ms); MNBT 8192 for prefill (no change);
k=11/15 (AL gains do not pay for the longer verify).

## 3b. Round 2: audit follow-ups, tested together once

An outside audit (`notes/audit-round2.md`) listed 10 bottlenecks. Five subagents built overlays for them
(`notes/{attention,drafter,comms,pov,fusions}.md`); everything was then booted together once
(`scripts/combined.sh`, results/combined/c1) and only bisected where a gate failed (`scripts/bisect_al.sh`, b1/b2).

| item | overlay / switch | result | decision |
|---|---|---|---|
| FA2 has no GQA packing for spec-verify queries; SWA layers cost 67 us each once the 2K window is full | `gqa_attn` (Triton GQA-packed paged attention for the 39 SWA + 5 drafter layers, decode/verify only) | step at 16K 19.5 -> 17.3 ms (TP2), 26.6 -> 24.5 ms (1 GPU); greedy 8/8 identical, mean abs dlp 0.0006 (rounding) | **adopted** |
| FlashInfer `seq_lens.cpu()` sync each step | `fi_nosync` (plan from host upper bound) | +3-5%, but greedy 2/8 identical, single-token dlp up to 0.58 | rejected (quality) |
| drafter: context K/V GEMM only over K/V rows; fc column-parallel; skip null-slot prefill rows | `draftopt` CTXKV / FC_TP / SKIP_PAD | ~0.2 ms/step, AL unchanged, target untouched by construction | **adopted** |
| drafter: score only the 64K most frequent tokens | `draftopt` VOCAB | long-context AL 5.6 -> 4.0 (cannot propose rare identifiers copied from the context), net -25% | rejected |
| drafter kernel_projection INT8, prompt-tail KV skip | `draftopt` KPROJ / TAIL | not run (AL / prefix-hit risk) | opt-in only |
| all-reduce kernel retune | `hostar2` sweep | current 4x256 already best; PCIe read/write overlap caps any gain at 5-7 us/call | no change |
| L2 prefetch of the next GEMM during all-reduces | `hostar2` + MUSE_HOSTPF | exact, but ~0.1 ms/step = inside noise | not adopted (opt-in) |
| greedy from per-rank local maxima instead of full logits gather | `lgreedy` | unit-tested only, ~0.2 ms/step, greedy-only | not adopted |
| pov: ceAR above the 64 MiB cap, FlashInfer global-layer split, bigger chunks | `pov` round 2 | chunking bit-identical (in env); FI split ~0 gain; MNBT 8192 -6% TTFT but KV pool -31% and 3.7 s stalls for a second agent | chunking in, MNBT stays 2048 |
| fused sandwich norms, qkv+gate GEMM, QK-norm+RoPE+KV | `mgfuse` | not bitwise / ~0.3 ms, never server-tested | opt-in only |
| FP8 KV | | 2-GPU pool (1.5M) already fits 1M context | not pursued |
| W4A8 prefill (Meta's INT8-activation format, `patches/w4a8`, spec-exact quantizer, decode untouched) | `w4a8` | cold TTFT 16K / 64K 5.22 / 22.5 -> **6.93 / 29.4 s (slower)**; KL vs BF16 +6% overall, +20% on code and generated tokens; greedy 8/8 (decode unchanged); 1 GPU does not fit 196K | rejected |

## 4. Where the time goes now

- Decode step at k=7, short context (17.1 ms): humming GEMMs 11.5 ms (~82% of the microbench bandwidth; the small
  q/k/v/gate/o GEMMs reach only ~500 GB/s), host all-reduce 3.0 ms (114 x 26 us), norms 1.4 ms, attention 0.85 ms.
- Prefill (16K cold): before `pov` 6.5 s = humming GEMMs 3.5 s at ~112 TFLOPS/GPU + ~3.5 s of copy-engine
  all-reduce memcpys serialized with compute. **`pov` overlay** (written by a subagent, verified here; details
  `notes/pov.md`): prefill chunks >= 1024 tokens are split into 3 row parts (640/768/640); each part's o_proj and
  down_proj all-reduce runs on the copy engines while the next part computes, and on the 39 SWA (FlashAttention)
  layers each part's KV write + attention + o_proj also runs per part. Loaded through a `.pth` import hook that
  wraps `MuseGlimmerForCausalLM.forward`, so the model file and the compiled decode graphs stay stock (decode
  bitwise identical, `greedy_ref` 8/8). 16K 6.5 -> 5.07 s (only 0.42 s still waiting on transfers); 64K cold
  28.5 -> 22.5 s; 128K 61.3 -> 49.8 s. Sweep: 2 parts 5.66/24.4 s, 3 parts 5.33/23.0, 3 parts + attention split
  5.24/22.6 (16K/64K), 4 parts worse. What remains is compute (and probably power-cap clock throttling at 280 W);
  the next lever is the 2048-token chunk cap that vLLM imposes with spec decode.

## 5. Correctness

NLL (bench/nll.py, 840 tokens): 0.9407-0.9409 for every served config (bf16 0.9419). Logprob set (3,916 tokens)
vs the bf16 server: mean |Δ| 0.007, top-1 99.6-99.7%. Needles 3/3 at 16K/64K/128K/250K on TP2. Tool calls:
streamed vs non-streamed parity PASS. The needle harness budget was raised from 256 to 1024 answer tokens:
Glimmer reasons before answering and one 1-GPU miss was a truncated answer, not a lost needle.

**KL vs Meta's BF16 checkpoint** (`bench/kl_ref.py`, notes/quality.md; corpus `data/quality/corpus.jsonl`, 294K tokens of
public code / diffs / prose plus Muse-generated chat and agentic-coding transcripts; reference
`data/quality/ref_bf16.npz` from the BF16 model served on TP2 with 26 of 52 layers prefetch-offloaded to host RAM,
fp32 lm_head output; results `results/w4a8/k1_kl_report.txt`). Current default (W4A16 fp16 + all overlays):

| slice | KL(BF16 ‖ served) x1e3 | top-1 agree | NLL BF16 -> served |
|---|---|---|---|
| all | 196 | 87.4% | 1.764 -> 1.715 |
| code | 51 | 93.6% | 0.900 -> 0.889 |
| model-generated tokens (`gen`) | 33 | 94.6% | 0.430 -> 0.399 |
| agentic transcripts (`tool`) | 366 | 80.8% | 2.535 -> 2.462 |

The 87% is dominated by high-entropy positions: where BF16's own top-1 probability is >= 0.9 (56% of positions)
agreement is 98.7%; below 0.5 (20%) it is 57%; near-ties (top-2 within 0.05) 40%. On public text (where the
served model did not generate the text) INT4 costs +0.9-5% perplexity: llama.cpp 0.625 -> 0.634, GSM8K 0.951 ->
0.965, vLLM source 0.838 -> 0.869, wikitext 1.823 -> 1.852, PyTorch Python 0.684 -> 0.733 (top-1 91-97%). On
Muse-generated text the INT4 model scores better than BF16 because it generated it. This is the cost of Meta's
INT4 weights; the serving changes themselves move logprobs by <= 0.007. Note: building the reference took host
MemAvailable down to ~1 GiB for ~5 min (26 offloaded layers pinned); it never needs to be rebuilt.
Agentic coding: DeepSWE v1.1, 79 of 113 tasks in one pass (2026-12-25; README, "What precision you are running").

## 6. One GPU (`launch/onegpu.sh`)

TP1 on GPU 0 (port 8031), util 0.95, INT4 lm_head + INT4 embedding, DFlash-2 k=7, FlashInfer on global layers.
Weights 15.5 GiB incl. drafter; KV pool 245K tokens in round 1 (266K with the round-2 overlays) -> 196K max-model-len, 4 sequences. Results
(`results/onegpu_r1b`, measured at 131K max len): prose/code greedy 100/187 tok/s, sampled 94/207, 4-stream
aggregate 240/411; agent stream 252-266 (short), ~200 (16K), 186-223 (64K); cold prefill ~1.8K tok/s (64K in
39 s); needles 3/3 at 16K/64K/120K; NLL 0.9409; tool parity PASS. The 131K agent case failed only because
131,072 max len left no room for 256 output tokens (hence the 196K default). Without the INT4 embedding the 1-GPU
server did not fit (0.35 GiB KV left: the BF16 table plus a ~2.5 GB fixed activation peak that disappears with
`embed4`).

## 7. Next

See `notes/next-steps.md`. Open: more DeepSWE passes, with `keepmsg`; vision (`use_ij_pos_encoding`); a drafter trained on agent
transcripts. Opt-in leftovers with no measured win: `lgreedy`, `hostar2` prefetch, `draftopt` KPROJ/TAIL. Closed: INT8
prefill without rotation (`w4a8`), FP8 KV, `fi_nosync`, draft vocab.
