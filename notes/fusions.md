# Decode-path model-file fusions (overlay `patches/mgfuse/`)

Owner: fusions agent, 2026-12-19. Audit round 2 items 4 (sandwich-norm part) and 5.

## TL;DR

Status at hand-back (2026-12-19 ~22:15; the main agent cut the work short for a combined run):

- `MUSE_FUSE_NORM=1` (sandwich norms, 2 custom ops per layer): implemented to be bit-identical to the compiled stock
  graph, but the kernel-level test vs the Inductor kernels FAILS bitwise: 74/128 cases identical; the rest have
  1-ulp differences in a few fp16 outputs of the normed tensors (h2 / next-layer h / final h; up to ~100 of
  2048 x 6656 elements at M=2048, 1-3 at M=8). The residual stream r2 is always identical, so the mismatch is in the
  second reduction or the FMA contraction of the fp32 r1/r2f fed to it (not yet located). Gain is also smaller than
  the trace suggested: 11.99 -> 8.91 us per layer at M=8 (both kernels, CUDA-graph replay) = ~0.16 ms/step over 52
  layers. => NOT ready: keep `MUSE_FUSE_NORM=0`; never booted in a server.
- `MUSE_FUSE_QKVG=1|dp` (qkv + gate in one GEMM): microbench on real weights saves 5.5 us (heur) / 7.2 us (dp) per
  layer at M=8 (~0.29 / ~0.37 ms per step over 52 layers); NOT bitwise (cannot be, see section 2) -> opt-in only, and
  NOT yet booted in a server (loader path, logprob/NLL untested). pov needs 2 small changes before it can run with it.
- `MUSE_FUSE_QKROPE`: not implemented (section 3).

## How to use

`patches/mgfuse/` is a complete model-file overlay (`muse_glimmer.py` = embed4's file + the fusions, plus
`mgfuse_ops.py`). List it AFTER `embed4` so its `muse_glimmer.py` wins (it already contains the embed4 change:
`quant_config` + `prefix` for `embed_tokens`):

    OVERLAYS=hostar_ce,hostll,lmhead4,embed4,mgfuse EXTRA_ENV=-e,MUSE_FUSE_NORM=1 ...

| switch | default (patches/mgfuse/env) | what | numerics |
|---|---|---|---|
| `MUSE_FUSE_NORM=1` | 0 | each layer's post-attn sandwich and post-ff sandwich (+ next layer's input norm / the final norm) as one custom op each (`vllm::mgfuse_sandwich_attn`, `vllm::mgfuse_sandwich_ff`) | bit-identical to the Inductor kernels they replace (see below) |
| `MUSE_FUSE_QKVG=1` | 0 | `qkv_proj` + `output_gate_proj` -> one `[q,k,v,gate]` humming GEMM (`self_attn.qkvg_proj`, humming's heuristic table for the fused N) | NOT bitwise (stream-K split points move) -> opt-in |
| `MUSE_FUSE_QKVG=dp` | 0 | same, with stream-K disabled for every M interval (data-parallel tiles: one fp32 accumulation per output tile, one fp16 rounding) | NOT bitwise; fewer roundings than the default -> opt-in |

With every switch 0 the overlay traces exactly the stock graph (same modules, same parameters, same ops); only the
compile-cache key differs (new file + the registered switches).

**Compile cache:** vLLM's torch.compile cache key (AOT `torch_aot_compile/<hash>` and the JIT dir) hashes the traced
source files and every env var registered in `vllm.envs`, but not arbitrary env vars. Without care, flipping
`MUSE_FUSE_*` with the same model file would reload the graph compiled for the other setting (silently wrong A/B, or a
crash for QKVG whose parameters differ). The overlay registers `MUSE_FUSE_NORM` / `MUSE_FUSE_QKVG` in
`vllm.envs.environment_variables` at import, so they are part of `envs.compile_factors()`. Every distinct setting
compiles once and is cached after that.

## Audit claims checked (round 2, items 4 and 5)

- Sandwich norms as Inductor `triton_red_fused__to_copy_add_rms_norm_{1,3}`, ~7.8 / ~8.2 us each at M=8, 52 x 2 per
  step: TRUE (rank-0 decode trace `results/profile/decode_df7_lmh4_rank0.md`: 7.81 / 8.22 us). The launch grid is
  `(M,1,1)` = (8,1,1) at the k=7 verify step (one program per token row, XBLOCK=1, R0_BLOCK=1024, 8 warps, 3 looped
  passes over 7 chunks); the audit's "grid=(1,1,1)" is not what this trace shows.
- qkv GEMM 14.9 us + output-gate GEMM 13.7 us per layer at M=8 (humming `Shape<8,64,256>`, stream-K on 82 SMs): TRUE.
- QK path = 3 Inductor kernels (q sum-of-squares `red_4` 1.54 us, k norm+rope `per_5` 2.05 us, q norm+scale+rope
  `poi_6` 3.14 us) + `reshape_and_cache_flash` 2.11 us per SWA layer: TRUE. Global (NoPE) layers: 2 kernels
  (combo `red_fused_4` + `poi_5`) + cache write.
- Upstream `compilation/passes/fusion/muse_glimmer_sandwich_norm_fusion.py` and `muse_glimmer_qk_rope_cache_fusion.py`
  exist in the image but both replace the pattern with aiter (ROCm) kernels; the qk-rope-cache pass also needs the
  KV-cache write inside the Inductor graph, which it is not here (`unified_kv_cache_update` is a splitting op, it
  runs in the attention piece). Neither is usable on CUDA.

## 1. Sandwich norms (`MUSE_FUSE_NORM=1`)

What the compiled stock graph computes (Inductor does NOT emulate the eager fp16 roundings inside a fused kernel):

    post-attn  (a = o_proj all-reduce output, r0 = layer input residual, fp16)
        r1  = r0 + a * rsqrt(sum(a^2)/N + 1e-8) * (w_post + 1)         fp32, never rounded to fp16
        h2  = fp16(r1 * rsqrt(sum(r1^2)/N + 1e-5) * (w_pre + 1))       -> gate_up GEMM
    post-ff    (d = down_proj all-reduce output)
        r2f = r1 + d * rsqrt(sum(d^2)/N + 1e-8) * (w_ff + 1);  r2 = fp16(r2f)   (residual stream, next layer input)
        h   = fp16(r2 * rsqrt(sum(r2f^2)/N + 1e-5) * (w_next + 1))     variance from the UNROUNDED r2f
        last layer: h = fp16(r2f * rsqrt(sum(r2f^2)/N + 1e-5) * w_final)    (final norm, fp32 weight, no +1)

Inductor emits two kernels for this (`_1`: post-attn sandwich; `_3`: post-ff sandwich + the next layer's input norm,
in-place into the all-reduce buffer), each `XBLOCK=1, R0_BLOCK=1024, num_warps=8, num_stages=1`, looping 3 times over
the 7 chunks of a 6656-wide row (one pass per reduction, then one for the output), reloading every input each pass.
These two kernels are NOT autotuned (single config; no `.best_config` file), so their numerics are stable across
compiles.

`mgfuse_ops.py` generates a Triton kernel per op with the SAME expression DAG (per-lane fp32 accumulators
`acc = where(mask, acc + x*x, acc)` over the chunks in order, `tl.sum` over the [1,1024] tile with 8 warps, the same
`rsqrt((s / 6656.0) + eps)`, the same multiply order so ptxas makes the same FMA contractions), but loads every chunk
once and keeps it in registers across the passes. Result: same reduction tree, same roundings -> bitwise identical
outputs was the goal; measured 8.91 us instead of 11.99 us for both kernels per layer at M=8 (9.38 vs 12.43 at M=32,
327 vs 356 at M=2048).

Bitwise check: `patches/mgfuse/tools/test_norm.py` imports the exact Inductor kernel sources from the served model's
compile cache (copied to `/tmp/mgfuse_ref/`: TP2 SWA piece, the last-layer piece with the final norm) and compares
outputs for M in {1,2,3,8,11,16,64,333,2048}, several seeds and 4 input distributions (incl. outliers x40):
**74/128 identical, NOT bitwise** (`results/mgfuse/test_norm.txt`). All 16 cases at M=1 and 2 identical, then the
mismatching fraction grows with M (roughly a constant per-row probability): every mismatch is |diff| = 1 ulp in a
few fp16 elements of h2 / h / h(final); r2 and r2(final) always identical. Candidates to check next: (a) the
`s / 6656.0` division and `rsqrt` lowering (Inductor may emit a different division form than the generated source),
(b) FMA contraction of `r0 + (a*rs1)*(w+1)` (identical after fp16 rounding, but the fp32 value feeds the second
sum of squares), (c) the per-lane accumulation order (unrolled vs Inductor's loop-carried `acc`). Compare the PTX of
both kernels around the second reduction.

Model integration: `MuseGlimmerModel.forward` (when the switch is on, single PP rank) computes layer 0's input norm
as before, then per layer calls `MuseGlimmerDecoderLayer.forward_mgfuse_norm`: attention -> `mgfuse_sandwich_attn`
-> MLP -> `mgfuse_sandwich_ff` (with the next layer's input-norm weight, or the final norm's for the last layer).
DFlash aux hidden states (layers 1/13/25/37/49 outputs) are the fp16 residual stream `r2` returned by the ff op, the
same values the stock code clones. The custom ops sit inside the piecewise-compiled pieces (they are not splitting
ops), so they are captured in the CUDA graphs like the Inductor kernels were.

## 2. qkv + output-gate GEMM (`MUSE_FUSE_QKVG=1|dp`)

One `MergedColumnParallelLinear(hidden, [q_total, kv_total, kv_total, q_total])` = per TP2 rank [2048|128|128|2048]
= N 4352, K 6656 (TP1: N 8704). Each rank holds exactly the shards QKVParallelLinear (q heads, its kv head) and
ColumnParallelLinear (gate rows) hold, concatenated along N (humming weight/scale/zero-point are all [N, ...] before
`process_weights_after_loading`, so concatenating checkpoint shards along N is valid). Loader: `orig_to_new_stacked`
gets `.self_attn.{q,k,v}_proj -> .self_attn.qkvg_proj` shards 0-2 and `.self_attn.output_gate_proj` (the stock
substring rule already renames the checkpoint's `.self_attn.gate_proj`) -> shard 3, ahead of the stock `.q_proj ->
.qkv_proj` rules (the vision tower keeps those); `packed_modules_mapping["qkvg_proj"]`. Requires total kv heads >=
TP size (true for TP1 and TP2: 2 kv heads). `MuseGlimmerAttention.project(h) -> (qkv, gate)` returns column views of
the one output (qkv row stride 4352 != its width 2304; the stock split already hands strided q/k/v views downstream).

Why it cannot be bitwise: humming runs these small-M GEMMs as stream-K over 82 CTAs. Each output tile's K range is
split across CTAs and the partial sums are combined THROUGH THE fp16 OUTPUT BUFFER (each partial rounded to fp16;
with more than 3 slices per tile the adds are fp16x2 atomics, i.e. order-nondeterministic). The split points depend
on the total tile count, which changes when N goes 2304 + 2048 -> 4352, so the rounding points move. (The configs
themselves are identical for qkv, gate and fused at M <= 128 on TP2; the partition is not.) An "identical partition"
trick (pretend 148 SMs so the fused grid reproduces both separate partitions) only works for some M on TP2 and needs
2 CTAs/SM co-resident or the stream-K fixup deadlocks: rejected.

Mode `dp` (stream-K off): every tile accumulates its full K in fp32 registers and rounds once -> strictly fewer
roundings than the default; deterministic. Microbench (real layer-5 weights, rank 0, `tools/bench_qkvg.py`):

| M | separate qkv+gate (us) | fused heur | fused dp (stream-K off, all M) | heur: outputs != separate | dp: != separate |
|---|---|---|---|---|---|
| 1 | 27.65 | 21.95 | 20.05 | 33% / 34% | 44% / 43% |
| 8 | 27.87 | 22.36 | 20.63 | 33% / 33% | 45% / 44% |
| 11 | 29.68 | 22.90 | 21.35 | 33% / 34% | 45% / 45% |
| 16 | 29.85 | 23.72 | 24.65 | 33% / 34% | 45% / 45% |
| 32 | 40.72 | 33.04 | 42.19 | 33% / 34% | 45% / 45% |
| 64 | 63.47 | 59.73 | 70.92 | 43% / 47% | 45% / 45% |
| 256 | 213.25 | 158.38 | 175.70 | 42% / 40% | 37% / 38% |
| 2048 | 1222.33 | 1141.53 | 1229.30 | 17% / 17% | 17% / 15% |

(qkv part / gate part; CUDA-graph replay timing, TP2 rank 0, layer 5, random N(0,1) fp16 inputs.) The differing
fraction is what fp16 rounding-point changes look like (a wrong layout would differ everywhere); the large max-ulp
numbers in the raw log are sign flips of values near zero. Because dp is slower than stream-K from M=16 up, the
shipped `dp` mode disables stream-K only for M <= 8 (`MUSE_FUSE_QKVG_DP_MAX`, default 8) and keeps humming's
configs above; `dpall` = stream-K off everywhere (analysis only). Not measured (run cancelled): accuracy of each
variant vs an fp64 reference (the bench now prints "% correctly rounded" and relative RMS error), and TP1 (N=8704).

Quality (same window, logprob_ref vs `results/ab_dtype/lp_bf16.json`, NLL):
not measured yet (no server run). Required before any adoption: greedy_ref compare (expected to diverge somewhere:
not bitwise), logprob_ref mean |dlogprob| vs lp_bf16 (must not exceed ~0.007), NLL 0.9407-0.9409, KL harness when
data/quality is populated.

## 3. QK-norm + q-scale + RoPE (+ KV write) (`MUSE_FUSE_QKROPE`): not implemented

Reasons (decided after reading the kernels; no code shipped):
- The KV-cache write cannot join: `unified_kv_cache_update` is a piecewise splitting op here, so it runs eagerly in
  the attention piece, outside the Inductor graph and outside the piecewise CUDA graphs (which may be captured without
  attention metadata). Moving it would change the splitting design, not just the model file.
- Without the cache write the fusion merges 3 Inductor kernels (~6.7 us per SWA layer at M=8, ~4.5 us per global
  layer) into one: ~0.15-0.2 ms/step at best (~1%).
- Exactness target is ill-defined: the q sum-of-squares reduction (`red_4`) and the k norm+rope (`per_5`) ARE
  autotuned by Inductor, and different compiles of the same model picked different configs (k: XBLOCK 1 vs 8 with
  2 warps; first-layer norm R0_BLOCK 2048 vs 8192), each with its own reduction tree. The stock default is therefore
  only bitwise reproducible per compile cache, and a single fused kernel (one num_warps) cannot mirror the 4-warp
  [16,32] q tiles and the 2-warp [8,128] k tiles at once. A bitwise version would have to be pinned to one compile's
  choices; a non-bitwise one would need the full quality gate for ~1%.
If someone picks this up: one program per 2 token rows, q as [16,32] chunks with the `red_4` accumulation order,
k as a [2,128] persistent tile, verify layouts in the TTGIR and bitwise against the cached kernels like test_norm.py.

## Measurements (same window)

None yet: the planned one-hold A/B (`patches/mgfuse/tools/ab_run.sh`: base / mgfuse-off / norm / qkvg heur / qkvg
dp, spec_sweep k=7 + greedy_ref + logprob/NLL + needles/toolcall for norm) never got the GPU lock before the main
agent stopped new experiments. Suggested invocation for whoever runs it:

    flock /tmp/qwen4-gpu.lock env QUALITY_RE='qkvg' GATES_RE='^norm$' patches/mgfuse/tools/ab_run.sh \
      "base|OVERLAYS=hostar_ce,hostll,lmhead4,embed4" \
      "off|OVERLAYS=hostar_ce,hostll,lmhead4,embed4,mgfuse" \
      "norm|OVERLAYS=hostar_ce,hostll,lmhead4,embed4,mgfuse EXTRA_ENV=-e,MUSE_FUSE_NORM=1" \
      "qkvgh|OVERLAYS=hostar_ce,hostll,lmhead4,embed4,mgfuse EXTRA_ENV=-e,MUSE_FUSE_QKVG=1" \
      "qkvgdp|OVERLAYS=hostar_ce,hostll,lmhead4,embed4,mgfuse EXTRA_ENV=-e,MUSE_FUSE_QKVG=dp"

Caveat for the greedy_ref identity check: the stock default is itself only reproducible per compile cache (several
of the small Inductor reductions around attention are autotuned and different compiles picked different configs,
see section 3), so "base" (cached compile) vs "off" (fresh compile of the overlay with every switch 0) is the A/A
that tells whether a fresh compile alone already moves the bits. Compare "norm" against "off" if base vs off differ.

## pov compatibility (patches/pov NOT edited; changes needed when the main agent says go)

- `MUSE_FUSE_NORM`: no pov change needed. pov's prefill path calls the layer norms / its own `_pov_sandwich`
  directly (eager-style fp16 rounding points, i.e. already different numerics from the compiled path); the compiled
  decode graph is the one that changes. The norm modules and weights are unchanged.
- `MUSE_FUSE_QKVG`: the module has `qkvg_proj` instead of `qkv_proj` + `output_gate_proj`, so:
  1. `_pov_proj(at, h)`: `return at.project(h)` when `hasattr(at, "project")` (mgfuse's `project()` also covers the
     unfused case), else the current two calls.
  2. `_pov_gate_mul(gate, attn)`: `gate` is a column view (row stride `q_size+2*kv_size+q_size`, unit column
     stride), so drop `gate.is_contiguous()` from the assert and index it 2-D in `_pov_gate_kernel`
     (`g_ptr + row*stride_g + col`, `stride_g = gate.stride(0)`), or pass `gate.contiguous()` (one extra copy).
  3. `_pov_qkv` already uses `qkv.stride(0)` and returns `qkv[:, q+kv:]` as v -> works with the strided qkv view.
  Nothing else in pov touches `qkv_proj` / `output_gate_proj`.

## Files

- `patches/mgfuse/muse_glimmer.py` (diff vs stock: `patches/mgfuse/stock.diff`), `patches/mgfuse/mgfuse_ops.py`,
  `patches/mgfuse/mounts.txt`, `patches/mgfuse/env`.
- `patches/mgfuse/tools/test_norm.py` (bitwise test vs the cached Inductor kernels), `tools/bench_qkvg.py` (fused vs
  separate GEMM, bitwise + timing), `tools/humming_cfg_probe.py` (humming heuristic tables), `tools/ab_run.sh`
  (one-hold A/B: spec_sweep k=7 + greedy_ref + optional logprob/NLL).
- Results: `results/mgfuse/`.
