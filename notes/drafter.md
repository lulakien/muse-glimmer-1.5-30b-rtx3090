# DFlash-2 drafter work (round 2, audit items 6 and 8) — `patches/draftopt`

Drafter: Meta's Muse-Glimmer-1.5-30B-INT4-assistant (QAT W4A16 g256, 5 SWA-2048 layers, hidden 6656, grouped
conv + candidate selector, shares the target's embedding and lm_head), humming dir
`~/data/models/muse-glimmer-1.5-30b-dflash2-w4a16`. Drafter-only changes cannot change what the target accepts
(spec decode verifies every token), so they are judged on step ms, acceptance length (AL, per position), prefill
time and VRAM.

## 1. Audit claims, checked against the traces

Trace `results/profile/decode_df7_lmh4_rank0.json.gz` (k=7, 1 stream, short context), one decode step = 17.0 ms;
the drafter (CUDA graph g3068) runs 2.36 ms of it:

| drafter piece (per step, rank 0) | us | audit said |
|---|---|---|
| `fc` (aux hidden states [8, 33280] -> 6656, INT4, replicated) | 144.5 | 144 — TRUE |
| context K/V: 5 x full `qkv_proj` (humming, N=3072/rank) on the 8 context rows, q discarded | 86.5 | (not in audit) |
| 10 x `kernel_projection` [1664, 6656] fp16 cuBLAS (`ampere_s16816gemm_fp16_128x64` 31.6 us + splitKreduce 1.8 us) | 334 | ~0.33 ms, 221 MB — TRUE |
| 5 layers: qkv 18 + attn 16.5 + o 13.2 + gate_up 82 + down 46 + 2 all-reduce 48 + norms/conv ~20 | ~1240 | |
| draft lm_head: humming INT4 over the full 101,024-row vocab shard (7 rows) | 404.9 | 405 — TRUE |
| + radix top-16 28.7, 2 host all-gathers (values, ids) 24.6, top-16 of 32 + glue ~12 | ~65 | |
| candidate selector: hidden_projection (cuBLAS fp16 [256, 6656]) 9.4, score_edges 2.6, walk 5.2 | 17 | |

Prefill (`results/profile/prefill16k_rank0.json.gz`, pre-pov), drafter work per 2048-token chunk: concat of the 5 aux
states 0.33 ms + `fc` 7.17 ms + norm 0.16 ms + 5 x full `qkv_proj` 3.52 ms (only K/V used) + K-norm/RoPE/cache
writes 0.33 ms = **11.5 ms** (audit: 13-15 ms). The draft query pass does not run on non-final chunks
(`num_speculative_tokens == 0`).

**Correction to item 8 (important for its safety analysis).** vLLM in this image already gives the drafter's KV
group its own manager, `DFlashSlidingWindowManager` (`vllm/v1/core/single_type_kv_cache_manager.py`): every
block below `num_tokens_main_model - tail_tokens` (tail = sliding_window + k * max_in_flight_steps) is left
null, the worker maps null blocks to PAD slots (`_prepare_dflash_inputs_kernel`: `ctx_block_id != 0`), and null
blocks are never cached. Its prefix-hit rule needs drafter blocks only in `[L - sliding_window + 1, hit)` for a
request of `L` tokens. With 2048-token chunks (< tail = 2055-2062) every chunk is entirely inside its own tail, so
today every prompt position's drafter K/V is written and cached. The prefix-caching hazard the audit worried about
(skipped K/V marked cached) exists only if one skips the *computation* while the blocks stay backed; skipping
blocks the way vLLM's manager does (null = unbacked) is safe by construction.

Extra lead found (not in the audit): the context K/V precompute (`_project_context_kv_token_major`, quantized
path) runs each of the 5 layers' full `qkv_proj` on the context rows and throws q away: 2/3 of 86.5 us per decode
step and of 3.52 ms per 2048-token prefill chunk is wasted.

## 2. What was built: overlay `patches/draftopt` (all opt-in by env, same mounts for A/B)

Files: `qwen3_dflash2.py` (model), `dflash2_speculator.py` (worker speculator), `draftopt_hook.py` + `draftopt.pth`
(scheduler hook, only active with MUSE_DRAFT_TAIL=1), `draft_vocab_order.npy` + `_special.txt`, `stock.sha256`,
`stock.diff`, tests `test_kproj.py`, `test_tail_prefix.py`. No drafter variant dir is needed: every option is
built at load time from the existing drafter dir and the target's lmhead4 checkpoint.

| env | item | what | status |
|---|---|---|---|
| `MUSE_DRAFT_VOCAB=/draftopt/draft_vocab_order.npy`, `MUSE_DRAFT_VOCAB_K=65536` | 2 | trimmed candidate head: top-65,536 ids + all 2,048 added/special ids = 67,584 rows (33,792/rank), Meta's packed INT4 lm_head rows read from `/models/model` (lmhead4 ckpt required, else load error), ColumnParallel humming layer; local top-16, ONE all-gather of (value,id) pairs (stock: two), top-16 of 32; ids ascending per rank so ties match the full head | smoke OK; A/B not measured |
| `MUSE_DRAFT_CTXKV=1` | extra | context K/V by one humming GEMM over only the K/V rows of the 5 layers (vLLM's MXFP8 `_context_kv_proj` path reused; k/v tensors teed at load incl. `zero_point`) | smoke OK; A/B not measured |
| `MUSE_DRAFT_FC_TP=1` | 3 | `fc` ColumnParallel (3,328 cols/rank) + all-gather (TP>1 only) | smoke OK; A/B not measured |
| `MUSE_DRAFT_SKIP_PAD=1` | 4a | skip fc + K/V projection for prefill rows whose drafter KV block is null (PAD write anyway); conservative CPU rule = stock manager rule with tail = 2048 + k*max(in_flight,2) plus 2 blocks margin. Pure waste removal: drafter cache bit-identical. Gains only when a chunk > tail (MNBT > 2048) or with TAIL | smoke OK, `MUSE_DRAFT_SKIP_PAD_CHECK=1` (syncs, debug) confirmed every skipped row was PAD |
| `MUSE_DRAFT_TAIL=1` | 4b | scheduler hook: during prefill the drafter group backs nothing below `prefill_end - tail` (vLLM's own null-block mechanism extended from chunk end to prompt end) -> all but the last ~2K prompt rows skip fc + K/V (~11.5 ms per 2K chunk at stock; -0.35 s at 64K, -0.7 s at 128K estimated) | smoke OK (check OK, 12K repeat got a full 11,776-token hit); **keep OUT of the combined run** (see risks) |
| `MUSE_DRAFT_KPROJ=int8g256` (also int8, int8izp, int4, int4g128, int4g64) | 1 | kernel_projection quantized at load by humming's own RTN (online-quant path of HummingLinearMethod) | microbench only; AL not measured -> opt-in only |

Proposed defaults are in `patches/draftopt/env` (VOCAB 64K, CTXKV, FC_TP, SKIP_PAD); KPROJ and TAIL stay opt-in.
`EXTRA_ENV` is applied after the overlay env file, so `EXTRA_ENV=-e,MUSE_DRAFT_VOCAB=` etc. A/B with the same mounts.

### Draft vocabulary (item 2)
`tools/draft_vocab.py` (port of the Qwen4 tool; two-stage because the image has no pyarrow: `--extract` on the host,
tokenization in the image) ranks Muse token ids by frequency in PUBLIC text only (UltraChat answers, CodeFeedback
answers, Turkish Wikipedia, 57K docs each, 58.7M tokens; weights 0.45/0.40/0.15). No session logs. Held-out coverage:

| domain | 32K | 48K | 64K | 80K | 96K |
|---|---|---|---|---|---|
| prose | 97.52% | 99.13% | 99.70% | 99.91% | 99.97% |
| code | 97.72% | 99.01% | 99.58% | 99.85% | 99.94% |
| Turkish | 96.67% | 98.45% | 99.32% | 99.73% | 99.90% |

Candidate selector interaction: candidates (top-16 per position) now come only from the kept set; the selector's
codebooks stay full-vocabulary and are indexed by global ids, so the anchor (bonus token, any id) still works. Only
the successor codebook could be trimmed (would save ~70 MB/GPU; not done). Expected: head 405 us -> ~135 us
(INT4 GEMM scales with rows; 67.6K/202K) + radix top-k 29 -> ~10 us + one gather instead of two (~-12 us):
**~-0.3 ms/step TP2, ~-0.55 ms/step on one GPU** (full head there is 202K rows). Tokens outside the set (~0.3-0.7%)
can never be proposed; the target still emits them.

### kernel_projection microbench (item 1, `results/drafter/test_kproj.txt`, real weights, one 3090)

| variant | proj rel err (mean) | coeff rel err | us/GEMM M=8 / 16 / 32 |
|---|---|---|---|
| fp16 cuBLAS (today) | 2.1e-4 | 1.9e-4 | 32.4 / 31.3 / 30.9 |
| int8 per-channel (fp zp) | 9.9e-3 | 9.1e-3 | 19.0 / 18.9 / 19.4 |
| **int8 g256** | 6.6e-3 | 6.1e-3 | 18.6 / 19.1 / 20.1 |
| int4 g256 | 1.1e-1 | 1.0e-1 | 10.3 / 12.3 / 15.3 |
| int4 g64 | 8.9e-2 | 8.1e-2 | 11.5 / 13.1 / 15.4 |

The weights are outlier-heavy (|w| max 0.91; int8 per-channel error 10x what Gaussian weights give). int8 g256 would
save ~14 us x 10 + the 10 split-K reduces (~18 us) = **~-0.16 ms/step**; INT4 (~-0.24 ms) has 10% coefficient error
and was never trained quantized: not recommended. TP-sharding kernel_projection does not pay (an all-gather costs
~10-14 us per call vs <=16 us saved).

## 3. Measured so far
- Smoke (TP2, general config + draftopt with VOCAB 64K, CTXKV, FC_TP, KPROJ=int8, SKIP_PAD(+CHECK), TAIL all on):
  boots (model load 8.06 GiB/GPU), CUDA graphs capture, coherent code/prose output, AL 3.1 on a mixed short run,
  12K prompt 4.6 s cold / 1.0 s warm (11,776 cached), SKIP_PAD_CHECK OK on every skipped row.
- Not measured (stopped by coordinator): step ms, AL / per-position A/B (`scripts/draft_ab.sh`, ready: spec_sweep +
  spec_al_bench + greedy_ref per config), agent_stream prefill/warm-turn, 1-GPU profile (`scripts/draft_ab1.sh`),
  greedy_ref identity.

Expected decode gains (from the trace numbers above, not measured): VOCAB ~-0.30, CTXKV ~-0.05, FC_TP ~-0.05 ms/step
(TP2, ~17.2 ms step -> ~16.8 ms); KPROJ int8g256 another ~-0.16 if AL holds. Prefill per 2K chunk: CTXKV ~-2.3 ms,
FC_TP ~-1.5 ms net of the gather (<1% of a ~0.6 s chunk).

## 4. Risks / open points
- VOCAB: AL loss expected negligible (coverage >= 99.3%) but unmeasured; needs `MODEL_DIR` with the packed INT4
  lm_head (lmhead4), raises at load otherwise. Adds ~112 MB/GPU (TP2) for the trimmed head copy.
- CTXKV: different GEMM shape than the fused qkv -> last-bit differences in drafter context K/V only.
- FC_TP: extra all-gather per step (graph-captured, host path) and per prefill chunk (13.6 MB/rank, CE/NCCL path);
  if the decode gather is slower than ~70 us it loses -> check step ms.
- None of the options run on the 1-GPU profile yet (FC_TP is a no-op at TP1; VOCAB/CTXKV should work but untested).
- TAIL (4b): safe for correctness (null blocks are never written or cached; target outputs unchanged), but it
  changes prefix-cache hit lengths: a request that shares a long prefix with an earlier request and diverges inside
  the earlier request's skipped region with a short suffix gets its hit shortened to ~`L - 2048` (recomputes up to
  ~2K target tokens, ~0.6 s TP2) where today it gets the full hit. Agent turns that extend a conversation are not
  affected (their window = previous tail + decoded tokens, which are written). Untested beyond the smoke; keep out
  until `test_tail_prefix.py` and agent_stream warm turns are run with it on vs off.
- SKIP_PAD is only useful with chunks > 2062 tokens (e.g. if the MNBT/chunk-size work raises the 2048 cap) or with
  TAIL; harmless otherwise (no rows skipped at 2048-token chunks without TAIL).
