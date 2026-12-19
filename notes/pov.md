# pov: prefill all-reduce overlap (patches/pov)

Port of the Qwen4 `pov` idea (~/ai/qwen4-35b-3090/patches/pov) to Muse Glimmer.
Enable: `OVERLAYS=hostar_ce,hostll,lmhead4,pov` (pov after hostar_ce: it replaces `/hostar/cear.py`); default in
launch/general.sh, agent.sh, long1m.sh since round 1 (`OVERLAYS=hostar_ce,hostll,lmhead4,embed4,pov`).
A/B with the same mounts: `EXTRA_ENV=-e,MUSE_PREFILL_OVERLAP=0`.

## Layout

| file | mounted at | |
|---|---|---|
| cear.py | /hostar/cear.py | hostar_ce's copy-engine all-reduce + async `start(x)` / `finish(h)` / `finish_parts(h)` and `2 * parts` host slots (Qwen4 pov's cear.py, env renamed); round 2: plain all-reduces above the 64 MiB cap run as consecutive cap-sized calls (`fits()` = one call, used by pov's parts) |
| muse_pov.py | site-packages | the overlapped prefill forward, Triton kernels, `install(module)` |
| muse_pov_hook.py | site-packages | stdlib-only meta-path hook: when `vllm.model_executor.models.muse_glimmer` is imported, runs it unchanged and calls `muse_pov.install()` (only if MUSE_PREFILL_OVERLAP=1) |
| muse_pov.pth | site-packages | `import muse_pov_hook` at interpreter start (every vLLM process) |

The model file is not replaced, so pov composes with overlays that replace `muse_glimmer.py` (embed4) in any
order, and the torch.compile cache key / decode graphs are exactly those of whatever model file is mounted.
(First version replaced muse_glimmer.py; moved to the hook so a changed model file does not force a recompile
with different inductor choices, and so embed4 + pov need no merged copy.)

## What it does

- `install()` wraps `MuseGlimmerForCausalLM.forward`. `_pov_use()`: batch >= `MUSE_POV_MIN_TOKENS` (1024)
  tokens, not capturing/compiling, `cudagraph_runtime_mode == NONE`, model already compiled once (the profile
  run compiles exactly as stock), single PP stage. Otherwise the original forward runs (decode, spec verify,
  CUDA graphs; max capture size is 176 tokens).
- `_pov_forward` (eager): rows split into `MUSE_POV_SPLITS` parts (default 3 -> 640/768/640 of a 2048 chunk,
  128-row grid). Per layer and part: o_proj partial -> `ce.start()`; `finish_parts` -> fused (all-reduce add +
  post-attn norm + residual + pre-ffn norm) kernel -> gate_up -> SiluAndMul -> down_proj partial -> `ce.start()`;
  `finish_parts` -> fused (add + post-ffn norm + residual + next layer's input norm) -> next layer's qkv/gate
  projections. With `MUSE_POV_ATTN_SPLIT=1` (default) the 39 sliding-window FlashAttention layers also run
  that part's KV write + attention + gate + o_proj right there (FA2 on the same cache with per-part
  query_start_loc/seq_lens; bottom-right causal alignment keeps the mask exact; one-request batches only), so
  the o_proj all-reduce of part i starts while part i+1 of the previous layer is still in flight. The 13
  FlashInfer global layers run attention on all rows.
- Kernels (fp32 math, stock fp16 rounding points): gemma norm, sandwich norm (+ optional fused partial-sum add,
  bit-identical to `add_` then norm), qk-norm + q scale + NeoX rope, sigmoid gate. Needed because eager vLLM IR
  ops are the multi-kernel `native` fallbacks here (`ir_op_priority` = native).
  `patches/pov/test_pov_kernels.py` checks them against the native ops (1-ulp level).
- Opt-in `MUSE_POV_ATTN_SPLIT_FI=1` (round 2): the 13 FlashInfer global layers also run attention per part (one
  extra `BatchPrefillWithPagedKVCacheWrapper` per part, planned once per forward from the full plan's parameters,
  KV length context + end of part, same pages / float workspace). Works (log: `split-attention layers: 39
  FlashAttention + 13 FlashInfer of 52`) but gains nothing measurable, see round 2; off by default.

## Env (patches/pov/env)

| var | default | |
|---|---|---|
| MUSE_PREFILL_OVERLAP | 1 | 0 = hook not installed (stock forward) |
| MUSE_POV_SPLITS | 3 | parts per batch; also sizes cear.SLOTS |
| MUSE_POV_PARTS | (unset) | relative part sizes, `/`-separated (e.g. `1/3/3/1`), overrides SPLITS |
| MUSE_POV_ATTN_SPLIT | 1 | per-part attention on the FlashAttention (SWA) layers |
| MUSE_POV_ATTN_SPLIT_FI | 0 | also on the 13 FlashInfer global layers (opt-in; changes the global attention's rounding, no gain) |
| MUSE_POV_CE_CHUNKS | 4 | cear.py: plain all-reduces up to N x VLLM_CE_ALLREDUCE_MAX_BYTES run as N cap-sized ceAR calls (bit-identical); 1 = NCCL above the cap (old) |
| MUSE_POV_MIN_TOKENS | 1024 | smallest batch that takes the overlapped path |
| MUSE_POV_ALIGN | 128 | part boundary grid |

## Results (2026-12-19, general profile: fp16, DFlash-2 k=7, fi_global, 2048-token prefill chunks)

Cold TTFT, `bench/agent_stream.py --contexts 16k,64k --reps 1 --warmup 1 --max-tokens 128` (results/pov/<label>/ttft.json):

| config | 16K s | 64K s |
|---|---|---|
| baseline (hostar_ce,hostll,lmhead4), final session | 6.72 | 28.60 |
| baseline, first session | 6.79 | 28.77 |
| 2 parts | 5.66 | 24.40 |
| 3 parts (768/768/512) | 5.47 | 23.55 |
| 3 parts (640/768/640) | 5.33 | 22.97 |
| 4 parts | 5.45 | 23.49 |
| parts 1/3/3/1 | 5.41 | 23.21 |
| parts 1/2/1 | 5.40 | 23.18 |
| 2 parts + attn split | 5.37 | 23.09 |
| **3 parts + attn split (default)** | **5.24-5.26** | **22.59-22.79** |
| same, final hook layout (results/pov/v2pov) | 5.22 | 22.55 |
| 4 parts + attn split | 5.44 | 23.40 |
| new general default (lmh4-emb4 checkpoint, OVERLAYS=...,embed4,pov; results/pov/v2emb) | 5.20 | 22.45 |

Default vs baseline: 16K 6.72 -> 5.22 s (-22%), 64K 28.60 -> 22.55 s (-21%).

Profiles of a cold 16K prefill (rank 0; results/profile/longdec_{pov2,as3}_rank0.md, baseline prefill16k_rank0.md):
baseline span 6.47 s; 2 parts 5.48 s (compute stream idle 1.06 s waiting on transfers: ~1.1 ms after o_proj
before the first part's all-reduce lands, ~1.3 ms before the next attention); 3 parts + attn split 5.07 s (idle
0.42 s, mostly around the 13 global layers). The copy engines are busy only ~1.9 s of the span; what is left is
compute: humming 3.99 s vs 3.48 s in the baseline profile. Microbench (tests/humming_layer_bench.py, B) says
640-768-row GEMMs cost only ~3% more per row than 2048-row ones, and even unsplit GEMMs (drafter, lm_head) were
~11% slower in the pov profile, so most of that is clocks (GPUs are power-limited to 280 W).

## Gates (final hook layout: results/pov/v2pov; earlier in-model-file version: results/pov/final_pov, same numbers)

- `bench/nll.py`: 0.9407 (ref 0.9409 +- 0.002; final_pov 0.9409). Note: its texts (and logprob_ref's short texts) are < 1024 tokens per
  request, so they exercise the stock path only.
- `bench/logprob_ref.py compare --ref results/ab_dtype/lp_bf16.json`: mean |dlogprob| 0.00689, top-1 99.62%
  (baseline 0.0069).
- Long prompts through pov (`logprob_ref.py --long`, vs the same server with MUSE_PREFILL_OVERLAP=0,
  results/pov/lp0): 20,232 tokens mean |d| 0.0020 / p99 0.032 / top-1 99.89%; 60,434 tokens 0.0019 / 0.033 /
  99.91%. (2 parts without attn split: 0.0021 / 0.0019.)
- `bench/needle.py --lengths 64000`: 3/3. The fullsuite prompts (`--lengths 16000,64000 --seed 926688508` and
  `123048743`): 3/3 at both lengths, same as baseline (results/pov/final_base). Single-length runs with seeds
  519288469 / 926688508 / 123048743 give 1/3 on the baseline too (the model writes a "Search memory" preamble and
  hits max_tokens=64; same text with and without pov).
- `bench/toolcall_parity.py`: PASS.
- Decode (`scripts/spec_sweep.sh 7`, same session, in-model-file version; results/spec/df7_pov, df7_base): pov prose greedy 135.1 tok/s, code 260.2 (step 17.5/17.4 ms)
  vs baseline 133.3 / 267.4 (17.4/17.4 ms): unchanged (AL varies run to run).
- Greedy decode vs baseline (`bench/greedy_ref.py`, 8 prompts x 256 tokens, ref results/pov/final_base):
  **8/8 identical, mean |dlogprob| 0.0** with the hook layout (stock model file -> same torch.compile artifacts).
  With the earlier version that replaced muse_glimmer.py (recompiled graphs): 7/8, common-prefix |dlogprob|
  0.00056, i.e. the level of two stock boots with separately compiled caches (stock vs
  results/greedy_ref_baseline.json: 7/8, 0.00063) -- one more reason for the hook.
- Kernel test (test_pov_kernels.py): ALL OK.

## Round 2 (2026-12-19 evening): MNBT with pov, FlashInfer global-layer split, ceAR cap

General profile defaults throughout (lmh4-emb4 checkpoint, `OVERLAYS=hostar_ce,hostll,lmhead4,embed4,pov`, fp16,
DFlash-2 k=7, MAXSEQS 8, UTIL 0.94); cold TTFT = `bench/agent_stream.py --contexts 16k,64k --reps 1 --warmup 1
--max-tokens 128`; everything in results/pov/r2/<label>.

### MNBT (`--max-num-batched-tokens`) with pov

Checked: with spec decode vLLM sets max_num_scheduled_tokens = max_num_batched_tokens (config/vllm.py
`_set_max_num_scheduled_tokens`, which even warns below 8192); 2048 is only the OpenAI API server's default.

| MNBT (label) | 16K s | 64K s | KV pool tokens | kept for activations GiB (alloc. peak) | used after boot | 16K warm decode tok/s (AL) |
|---|---|---|---|---|---|---|
| 2048 (m2048) | 5.205 | 22.409 | 1,482,197 | 1.87 (1.31) | 21208 MiB | 186.2 (3.67) |
| 4096 (m4096) | 5.092 (-2.2%) | 21.850 (-2.5%) | 1,313,028 (-11.4%) | 2.55 (1.46) | 20404 MiB | 186.3 (3.67) |
| 6144 (m6144) | 5.026 (-3.4%) | 21.702 (-3.2%) | 1,177,121 (-20.6%) | 3.08 (1.61) | 19728 MiB | 185.7 (3.67) |
| 8192 (m8192) | 4.883 (-6.2%) | 20.929 (-6.6%) | 1,025,967 (-30.8%) | 3.84 (1.77) | 18844 MiB | 185.7 (3.67) |
| 8192 + ceAR chunking (c8192) | 4.892 | 20.951 | 1,025,967 | | 18842 MiB | 185.6 (3.67) |
| 8192, pov off (m8192off) | 6.978 | 29.347 | 1,078,980 | 3.42 (1.77) | 19278 MiB | 186.4 (3.67) |

- 8192 gains more than 6144 partly because 16K/64K split into whole 8192 chunks (6144: 6144 + 6144 + 4096).
- KV pool: the extensible KV cache is sized after warmup and keeps free the larger of the allocated peak and torch's
  reservation growth during warmup; that growth scales with MNBT (stock: 1.75 GiB at 2048, 3.42 at 8192). pov adds
  0.12 GiB at 2048 and 0.42 GiB at 8192 (per-part buffers in the caching allocator): 1.7% / 5% of the pool. At 8192
  general's pool (1.03M tokens) is below long1m's 1,048,576-token context (long1m itself, MAXSEQS 2, not booted at 8192).
- Decode step unchanged: 16K warm-turn decode 185.6-186.4 tok/s at the same AL (3.667) for every MNBT (decode steps
  are <= 176-token CUDA graphs; MNBT does not touch them). The 64K warm turns differ in AL between MNBT values
  because the chunk boundaries change the prompt's rounding and the greedy continuation diverges somewhere (pov on
  and off at the same MNBT 8192: same 64K warm-turn AL, 4.714).
- Pinned host buffer: sized by the cap, not the parts: 4 KiB + 2 x SLOTS (6) x 64 MiB = 768 MiB, any MNBT. pov's
  per-part all-reduces at MNBT 8192 are <= 2816 rows x 13,312 B = 37 MB, under the cap (3 parts fit up to ~15K).

### ceAR 64 MiB cap

- Above the cap a plain all-reduce went to NCCL. With pov that is only the n x 6656 fp16 tensors outside the layer
  loop once n > 5041 (the embedding all-reduce: `[pov] ceAR: 109051904 B all-reduce above the 67108864 B cap` at
  MNBT 8192). Without pov every layer's all-reduce at MNBT 8192 is 109 MB, which is why the stock path gets slower
  at 8192 than at 2048 (6.98 / 29.35 s vs 6.72 / 28.60).
- cear.py now runs plain all-reduces up to `MUSE_POV_CE_CHUNKS` (4) x cap as consecutive equal, 16-byte aligned
  slices, each a plain call (same slot ring, finished before the next starts, so it only adds order to the SLOTS
  argument); the same two-operand sum per element, so bit-identical to NCCL; host buffer unchanged. pov's async
  parts check `fits()` (one call, <= cap).
- `patches/pov/test_ce_chunk.py` (2 GPUs): torch.equal vs NCCL for fp16/bf16/fp32 at cap + 16 B, 1.5x, 2x, 4x cap and
  8192/8191/6144/5100/16384 x 6656, the out= path, bounds + CUDA-graph guard, and interleaved with pov's async
  parts: ALL OK. 8192 x 6656 fp16: NCCL 13.5 ms, chunked ceAR 11.0 ms.
- pov TTFT at MNBT 8192: no measurable change (4.892 / 20.951 vs 4.883 / 20.929 s): only ~1 such call per chunk. It
  helps the stock path at large MNBT and keeps pov off NCCL if a part ever exceeds the cap (MNBT > ~15K).

### Concurrency: a second agent joins (`bench/concurrency.py --levels 1,4 --join-tokens 150000`)

| MNBT | newcomer TTFT (149.5K tok) | first agent decode during it | first agent max stall |
|---|---|---|---|
| 2048 (c2048) | 60.8 s | 7.5 tok/s | 1.00 s |
| 4096 (c4096) | 58.9 s (-3.2%) | 4.4 tok/s | 1.94 s |
| 8192 (c8192) | 56.0 s (-8.0%) | 2.5 tok/s | 3.68 s |

First agent before the join: 280-320 tok/s. N=4 aggregate 392 / 392 / 387 tok/s, no errors (mixed decode + prefill
batches take pov's split GEMMs with unsplit attention). A prefill chunk is one engine step for every stream, so the
other streams get one decode step per chunk: their stall grows linearly with MNBT.

### FlashInfer global-layer split (opt-in `MUSE_POV_ATTN_SPLIT_FI=1`)

Same window, MNBT 2048 (fi0 = off, fi1 = on; fi1 logs `split-attention layers: 39 FlashAttention + 13 FlashInfer of
52`): 16K 5.244 -> 5.221 s (-0.4%), 64K 22.593 -> 22.564 s (-0.1%): noise. Cold 16K profiles
(results/profile/longdec_r2fi{0,1}_rank0.*): span 4968 -> 4931 ms, compute-stream idle 408 -> 362 ms. The 141 ms wait
before the global attention (n=105) is gone, but the wait after o_proj / down_proj before the next sandwich grows
195 -> 277 ms: around the global layers the copy engines are the limit, so starting the attention earlier mostly
moves the wait. The per-part runs also cost a little (FlashInfer prefill 171 -> 177 ms over 3x the launches, plus 221
split-KV merges, 11.5 ms), and the per-part plans (other q length -> other tile / split-KV choice) change the global
attention's rounding. So it stays opt-in and off.

### Verification of the merged patches/pov (results/pov/r2/fin_lmh4, fin)

- Kernel test (test_pov_kernels.py): ALL OK. test_ce_chunk.py: ALL OK (above).
- Default behaviour at MNBT 2048 is unchanged code-wise: chunking never fires (no `[pov] ceAR` line; the largest
  all-reduce is 2048 x 6656 x 2 = 27 MB) and the FlashInfer split is off (`39 FlashAttention + 0 FlashInfer`).
- fin_lmh4 (round-1 comparison setup: lmh4 checkpoint, `OVERLAYS=hostar_ce,hostll,lmhead4,pov`): greedy_ref vs
  results/pov/final_base **8/8 identical, mean |dlogprob| 0.0**; long prompts vs pov off (results/pov/lp0): 20,232
  tokens mean |d| 0.00203 / p99 0.032 / top-1 99.89%, 60,434 tokens 0.00189 / 0.033 / 99.91%, the round-1 numbers.
- Observation: those long-prompt numbers are not bit-reproducible run to run with pov on, even with identical code
  and mounts: 20K mean |d| vs pov off = 0.001980 (as3), 0.002042 (final_pov), 0.002026 (v2pov), 0.002035 (fin_lmh4);
  nll 0.211938-0.211959 (pov off 0.211612). Decode (greedy_ref, < 1024-token prompts, stock path) is bitwise stable.
  Not investigated (out of time); a nondeterministic split-K / reduction in one of the per-part GEMM shapes
  (640 / 768 rows) is the first suspect. Size is far below the pov-vs-stock difference and the gates' noise floor.
- Default general profile with the merged pov (fin, emb4 + embed4): 16K 5.235 s, 64K 22.578 s (m2048 5.205 / 22.409,
  fi0 5.244 / 22.593: same), KV pool 1,482,197 (unchanged).
- Not done (stopped on request): gates at MNBT 8192 (long-prompt logprobs vs 2048, needles), FlashInfer-split
  numerics vs pov off.

### Recommendation

- Keep MNBT 2048 (the current default) in agent.sh and long1m.sh. long1m cannot afford the pool loss, and for agents
  the stall of the other streams is what is felt.
- general.sh: MNBT 8192 gives -6% cold TTFT (and -8% for a 150K newcomer) for -31% KV pool and 3.7x longer decode
  stalls of the other streams during a long prefill; 4096 gives -2.5% for -11% pool and 2x stalls. Worth it only
  for single-stream bulk ingestion; offer it as an opt-in (MNBT=8192), and run the MNBT-8192 quality gates first:
  the chunking changes the prompt's rounding (64K warm turns diverge), expected to be at the level of pov itself.
- Audit item 9 ("-5-8% cold prefill"): MNBT 8192 alone gives -6.2% / -6.6%, with the costs above; the FlashInfer
  split gives ~0.
