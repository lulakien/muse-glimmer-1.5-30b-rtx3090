# Attention backend for spec-decode verify (round 2, audit item 1)

Owner: attention subagent, 2026-12-19. Overlay `patches/gqa_attn` (new files only, no stock file replaced).

## 1. Audit claims, verified

Traces `results/profile/longdec_gen128k_{rank0 (ATTN=fa), figl (fi_global), FLASHINFER (fi)}_rank0.json.gz`
(128K-token cached prompt, k=7, 22 decode steps; analysis scripts in this note's appendix).

| claim | verdict | evidence |
|---|---|---|
| FA2 on the 39 SWA + 5 drafter layers costs 14.8 us at short ctx, 66.6 us once the window is full | TRUE | figl trace: 968 `flash_fwd_splitkv_kernel` calls (44/step) avg 66.6 us = 2.93 ms/step. Microbench (CUDA graph, L2 flushed): FA2 SWA q=8 10.0 us at 200 tokens, 59.7 us at 2K/16K. Cause: FA2 has no GQA packing for q_len > 1 and, inside the graph, runs 16 CTAs (one per query head) each walking the whole 2K window. |
| `seq_lens.cpu()` under `gpu_sync_allowed()` with spec tokens blocks async scheduling | TRUE | flashinfer.py:1946-1955 (sync whenever `num_speculative_tokens > 0`). In figl the first FlashInfer `build()` of every step spends 15.0-17.0 ms inside one `cudaMemcpyAsync` (DtoH) waiting for the GPU; afterwards build + graph launch (`cudaGraphLaunch` alone 0.65-0.77 ms) run while the GPU idles: ~1.0 ms bubble before the first kernel of each step + ~0.55 ms of small gaps around the build's H2D copies = 1.6 ms/step idle at 128K (GPU busy 91.3% vs 99.5% for ATTN=fa, which has zero gaps > 15 us). |
| 4 KV-cache groups -> FlashInfer `build()` runs 4x | TRUE for ATTN=fi only | fi: 88 FlashInfer builds / 22 steps (3 SWA groups + 1 global; ~0.3-0.8 ms CPU each after the sync) -> 2.7 ms/step of GPU gaps. fi_global: 1 FlashInfer build/step (global group) + 4 FA builds (3 SWA + drafter, ~10 us each). The three SWA groups have different block tables (separate block allocations), so only the host plan, not the page-index metadata, would be shareable. |
| FlashInfer would be ~4x faster than FA2 on SWA layers | TRUE (kernel only) | microbench SWA q=8 2K: FlashInfer 12.8 us vs FA2 59.7 us. In the fi trace: 12.6 us + 3.4 us merge per SWA call. |
| drafter on FA2 regardless of ATTN | TRUE | the drafter is non-causal SWA; `load_dflash_model` selects with `speculative_config.attention_backend` (None -> auto -> FLASH_ATTN on sm_86) and inherits `backend_per_kind`; both the fi and TRITON_ATTN traces still show 110 FA2 calls (5/step). |

## 2. What was built

### 2a. `patches/gqa_attn` (new files only; env `MUSE_GQA_ATTN=1`)

`muse_gqa_attn.py`: a Triton paged-attention kernel for queries of <= 16 tokens per request (spec-decode verify,
DFlash-2 drafter queries, plain decode), plus a wrapper around `FlashAttentionImpl.forward` installed by an import
hook (`muse_gqa.pth` -> `muse_gqa_hook.py`, same mechanism as pov; stdlib-only no-op unless `MUSE_GQA_ATTN=1`).

- GQA packing: all (query token, query head) rows that share a KV head form one tile (target k=7: 8 x 16 = 128
  rows per KV head; drafter: 8 x 4 = 32), so each KV tile is read once per m-tile instead of once per head.
- Split-KV with the split boundaries computed on the GPU from the device `seq_lens` (no host plan, no sync, fixed
  grid -> captured in the FULL CUDA graphs of the target and the drafter); a second small kernel merges the fp32
  split partials with log-sum-exp weights. Empty splits only write lse = -inf and are skipped by the merge;
  splits get at least `MIN_TILES` tiles so short contexts use few splits; `SPLITS` is divided by the batch size.
- Masks follow vLLM's FA2 call exactly (bottom-right causal, window_size_left = sliding_window - 1, the drafter's
  non-causal symmetric window); masked edge tiles + unmasked interior tiles.
- Numerics as FA2: fp32 QK^T accumulation, exp2 softmax on scores * scale * log2(e) in fp32, P rounded to fp16
  for the PV MMA with fp32 accumulation, fp32 partials. Only tile/split boundaries (summation order) differ.
- Eligible layers: FA layers with auto (fp16/bf16) KV cache, no ALiBi/sinks/softcap, decoder self-attention,
  head size 64/128/256, no DCP, no mm-prefix / R-SWA. Everything else (prefill, mixed batches, pov's per-part
  prefill attention, max_query_len > `MUSE_GQA_QMAX`) calls the stock FA2 path unchanged; the KV-cache write and
  the metadata builder are untouched.
- Knobs: `MUSE_GQA_KINDS` (default `swa,draft,full`), `MUSE_GQA_QMAX` (16), `MUSE_GQA_CFG_{SWA,DRAFT,FULL}`
  = `BM,BN,SPLITS,warps,stages[,MIN_TILES]`.
- With `ATTN=fi_global` it takes the 39 SWA layers + the 5 drafter layers; with `ATTN=fa` all 52 target layers +
  drafter (global-layer prefill then runs FA2 and pov also splits the global layers' prefill attention).
- Test/microbench: `patches/gqa_attn/test_gqa_attn.py` (360 correctness cases vs an fp32 reference and FA2, both
  KV layouts, B=1/3, q=1/8/11, ctx 5..5000, all three kinds, TP2 and 1-GPU head counts).

### 2b. `patches/fi_nosync` (replaces `flashinfer.py`, 59-line diff; env `MUSE_FI_NOSYNC=1`)

For a pure spec-decode batch on the FULL-cudagraph fa2 decode wrapper, FlashInfer's host plan uses
`seq_lens_cpu_upper_bound` (optimistic: all drafts accepted) instead of `seq_lens.cpu()`, and after planning the
device `last_page_len` is recomputed from the device `seq_lens` so that `(pages_ub - 1) * page_size +
last_page_len` equals the exact length (`paged_kv_t::get_length`, int32 wrap-around exact; a request without pages
returns 0). FlashInfer 0.7.6's paged prefill kernel clamps every KV chunk to the device `kv_len`
(`chunk_start = min(kv_tile_idx * chunk + kv_start_idx, kv_len)`), so an over-estimated plan only adds empty
chunks whose lse = -inf is dropped by the merge (cascade.cuh handles -inf states). Mixed/prefill batches and eager
(non-graph) decode keep the stock (syncing) path.

## 3. Verified so far (2026-12-19, before the plan change; no end-to-end server run yet)

Kernel microbench, one RTX 3090, inside a CUDA graph with a 32 MB L2 flush between calls (flush subtracted),
batch 1, q_len 8 (k=7), `patches/gqa_attn/test_gqa_attn.py --bench`; us per call. TP2 shapes = 1 KV head
(target) / 4 KV heads (drafter); "1g" = one-GPU shapes (2 / 8 KV heads). gqa = tuned defaults now in the file
(SWA/draft rows: best config of the sweep, which is the default; full rows: the default (128,32,64,8,2,4)).
Absolute numbers drift ~10% between holds (clocks at 280 W); compare within a row.

| layer kind | ctx | FA2 (vLLM build) | FlashInfer (kernel+merge, no plan cost) | gqa |
|---|---|---|---|---|
| target SWA, TP2 | 200 | 10.7 | 13.9 | 9.7 |
| target SWA, TP2 | 2K (window full; same at any longer ctx) | 67.9 | 14.5 | 15.0 |
| target SWA, 1g | 2K | 68.0 | 15.5 | 18.6 |
| drafter (non-causal SWA), TP2 | 200 / 2K | 10.2 / 67.2 | 9.8 / 13.3 | 8.5 / 16.4 |
| drafter, 1g | 2K | 66.5 | 20.6 | 21.5 |
| target global, TP2 | 200 | 10.8 | 13.8 | ~12.5 |
| target global, TP2 | 16K | 463 | 27.7 | 31.0 |
| target global, TP2 | 128K | 3266 | 96.9 | 137.7 |
| target global, 1g | 16K / 128K | 464 / 3340 | 38.6 / 171.5 | ~52 / ~259 |

Per decode step (k=7, TP2), SWA + drafter attention at >= 2K context: FA2 44 x ~60-68 us = 2.6-3.0 ms -> gqa
44 x ~15-16 us = ~0.7 ms (-2.0 to -2.3 ms/step), with no host work. The global layers are better left on the
FlashInfer kernel (1.4x faster than gqa at 128K), which is why `fi_nosync` exists: it removes FlashInfer's
per-step sync (the ~1.6 ms/step GPU bubble of `fi_global`, section 1) while keeping its kernel.

Correctness: 360 cases (B=1/3, q=1/8/11, ctx 5..5000, both KV layouts, causal SWA / non-causal SWA / global,
TP2 and 1-GPU head counts, several tile configs incl. SPLITS=1): max |gqa - fp32 ref| within 1.38x of
max |FA2 - fp32 ref| (both ~6-7e-5 at fp16 outputs), no non-finite values.

Integration check (CPU-only container): with the overlay mounts and `MUSE_GQA_ATTN=1 MUSE_FI_NOSYNC=1`, importing
`vllm.v1.attention.backends.flash_attn` installs the wrapper (`FlashAttentionImpl.forward` replaced,
`_muse_gqa_installed=True`) and the patched `flashinfer.py` imports with `_FI_NOSYNC=True`.

NOT yet verified: any server boot with the overlays (FULL-graph capture of the Triton kernels in the target and
drafter graphs, fi_nosync's upper-bound plan at runtime), step ms, agent-stream decode, prefill TTFT, greedy_ref,
NLL, needles, tool parity, the 1-GPU profile, 128K trace. Next idea for the global-layer kernel (not coded):
skip the softmax rescale when no row max moved (exact), conditional per tile.

## 4. How to run (for the combined test)

- Recommended: `ATTN=fi_global` (default) + `OVERLAYS=...,gqa_attn,fi_nosync` -> SWA + drafter on gqa, global
  layers on FlashInfer without the sync. Prefill path is unchanged (FA2 SWA + FlashInfer global; fi_nosync only
  touches pure-decode FULL-graph batches), so NLL / prompt-logprob gates should be bit-identical to baseline;
  decode outputs change only by summation order on the SWA/drafter layers (and FlashInfer split boundaries
  planned from the upper bound on the global layers).
- Lower-risk subset: `OVERLAYS=...,gqa_attn` only (keeps the FlashInfer sync bubble on the global layers).
- Alternative without FlashInfer: `ATTN=fa` + `gqa_attn` (all 52 layers + drafter on gqa; no host plan at all;
  global layers ~1.4x slower than FlashInfer at 128K; global prefill moves to FA2 and pov splits it too).
- 1 GPU: same overlays appended to `lmhead4,embed4`.
- Log lines to check: `[gqa_attn] GQA-packed verify attention enabled ...` and one `[gqa_attn] <kind> layers: ...`
  per kind/shape at first use (swa 16/1 + draft 16/4 on TP2).
- A/B with the same mounts: `EXTRA_ENV=-e,MUSE_GQA_ATTN=0` / `-e,MUSE_FI_NOSYNC=0`.

## Appendix: trace analysis helpers

`/tmp/attn_work/{gaps2.py,stepgaps.py,builds.py,builds2.py}` (scratch, not in the repo): GPU idle gaps per step
with the CPU stack during each gap; FlashInfer/FA `build()` counts and CPU time excluding the sync wait.
