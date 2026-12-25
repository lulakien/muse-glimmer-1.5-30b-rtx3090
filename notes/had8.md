# Hadamard-128 INT8 prefill (`patches/had8`)

Idea and first implementation: kats1123, [issue 1](https://github.com/lulakien/muse-glimmer-1.5-30b-rtx3090/issues/1)
(NVFP4 checkpoint, BF16 conversion, same `pov` / host all-reduce overlays). This is our own version for Meta's INT4
codes.

## Why

Prefill is GEMM-bound: 80% of a cold 16K prefill was humming fp16 GEMMs (`results/profile/longdec_fp16pf_rank0.md`).
sm_86 runs INT8 tensor-core math at up to twice the fp16 rate. Our first try (`patches/w4a8`, INT8 activations as Meta
specifies them) lost quality (KL +6%) because a per-token scale is set by the largest activation, and real activations
peak at 14-28x their rms.

A Hadamard rotation spreads those peaks: `y = x W^T = (x H)(W H)^T / 128`, with H the 128-point Walsh-Hadamard matrix.
Both rotated factors look Gaussian, so plain symmetric INT8 (per token / per output row) is accurate.

## How

- `had8.cu`, `weight_kernel`: reads the serving copy of the weights (packed uint4, humming's 16-bit layout) and writes
  INT8 `W H` for one layer. The codes are integers of at most 15 and H is +-1, so the transform is **exact integer
  arithmetic**, two rows packed in one int32. The zero point only touches column 0 of each 128 block. All shapes match
  a float64 reference except rounding ties (1.5e-4 of the codes off by one).
- Cost: 0.63 ms for all five projections of a layer (TP2), ~33 ms per chunk.
- `act_kernel`: transform + per-token quantization of the activations, 7-86 us per call.
- The GEMM is vLLM's own `cutlass_scaled_mm` below 1,024 rows, and `had8_gemm.cu` from there on (next section).
- `muse_had8.py`: one scratch buffer per role (231 MiB per GPU for all five). `pov` calls every linear once per part;
  a layer is expanded before its first part and reused by the others (kats1123 measured +11-13% from this).
- Every weight of every layer is checked against the fp16 kernel at boot on 64 random rows. Expected relative error is
  1.2-1.3% in all 52 layers; above 2.5%, or NaN, the server does not start. The worst layer per role is logged. With
  `MUSE_HAD8=1` and weights it does not support, the server does not start either (it used to fall back to fp16).
- A token whose activations contain NaN or Inf gets a NaN scale, so its output row is NaN as with the fp16 kernel (the
  INT8 codes alone would turn it into finite numbers).
- The scratch is allocated in the memory-profiling pass, so the KV pool is sized around it.
- Only `pov`'s eager path uses it: steps with at least 768 tokens in total (`MUSE_HAD8_MIN_TOKENS`; below that, expanding
  the weights costs more than the faster GEMM saves). Decode-only steps and short prefills run
  the same W4A16 kernels as before. **Spec-verify rows of other streams that share a step with a prefill chunk go
  through the INT8 path too**, so with several agents some generated tokens are verified by the INT8 MLP. With
  `prefillsched` that is one step in 16 while a long prefill is running, and none for a single stream after its own prefill.

## Our own GEMM tile

vLLM compiles one INT8 tile for every shape: 128x128x64 with 5 pipeline stages. `had8_gemm.cu` instantiates the same
CUTLASS kernel with a 128x256x64 tile and 3 stages. The sum is an exact int32 and the scaling after it is copied from
vLLM's epilogue, so **every output bit is the same**; the server checks that at boot on one matrix per role and does not
start if it differs (`MUSE_HAD8_GEMM_MIN_ROWS=0` switches the tile off).

Time against vLLM's kernel, sustained at the power cap (`results/had8_gemm`, `tests/had8_gemm_bench.py`):

| rows | 1,024 | 1,280 | 1,408 | 1,536 | 2,048 |
|---|---|---|---|---|---|
| gate_up 19968 x 6656 | -10% | -6% | -8% | -8% | -9% |
| down 6656 x 9984 | -2% | -8% | -4% | +5% | -11% |

A 4,096-token chunk runs as parts of 1,280 / 1,408 rows on two GPUs, one GPU runs 2,048 rows at once. Also tried: 4 stages
(1% slower), 256x128x64 (better on some shapes, 8% worse on down at 1,408 rows), 256x256x64 and a 128-deep tile (both
crash in CUTLASS's setup, probably because they need more shared memory than an SM has). Below 1,024 rows vLLM's smaller tile fills the 82 SMs better.

## Switches

| var | default | |
|---|---|---|
| MUSE_HAD8 | 1 (overlay env) | 0 = fp16 prefill GEMMs with the same mounts |
| MUSE_HAD8_ROLES | see `patches/had8/env` | projections that use INT8, "/"-separated: qkv gate o gate_up down |
| MUSE_HAD8_MIN_TOKENS | 768 | steps with fewer tokens keep the fp16 GEMMs |
| MUSE_HAD8_GEMM_MIN_ROWS | 1024 | rows per part from which our tile replaces vLLM's; 0 = never |
| MUSE_HAD8_CHECK | 0 | log the relative error vs the fp16 kernel per role on the first N real prefill calls |
| HAD8_CACHE_DIR | /root/.cache/had8 | compiled kernels, keyed by source hash |

## Which projections use INT8 (KL decides)

TP2, 280 W, 2,048-token chunks except in the bold row. KL is `KL(BF16 || served)` x1e3 over the 294K-token corpus,
paired differences against fp16 prefill at the same chunk size (195.87; 195.92 at 4,096) with bootstrap intervals
(`results/had8/kl_roles.md`, `results/had8/kl_final.md`; bold row TTFT: `results/adaptk/agent10/ttft2.log`).

| INT8 projections | cold TTFT 16K / 64K | KL change | code slice | generated tokens |
|---|---|---|---|---|
| none (before) | 5.24 / 22.6 s | | | |
| gate_up, down | 4.04 / 17.8 s | +0.16 [-0.20, +0.51] | +0.38 | +0.20 |
| + qkv, gate | 3.91 / 17.3 s | +0.68 [+0.32, +1.05] | +0.67 | +0.39 |
| + o_proj (all) | 3.83 / 16.9 s | +1.83 [+1.24, +2.43] | +0.61 | +0.52 |
| **gate_up, down with 4,096-token chunks (what the profiles ship)** | 3.82 / 16.7 s | **+0.59 [+0.23, +0.98]** | +0.34 | +0.21 |
| for comparison: `w4a8` (Meta's INT8 activation spec, no rotation) | 6.93 / 29.4 s | +12 | +10 | +7 |

The other runs used 2,048-token chunks, where the last < 1,024 rows of every text still run in fp16. With the final
4,096-token chunks more rows use INT8, and against an fp16 control at the same chunk size (`results/had8/kl_final.md`)
the MLP-only default costs **KL +0.59 [+0.23, +0.98], i.e. +0.3%** (195.92 -> 196.50; code +0.34, generated tokens
+0.21, top-1 agreement -0.05 points). **The shipped version, with INT8 from 768 tokens per step on, measures +0.74 [+0.43, +1.07] or +0.4%** (code +0.37, generated
tokens +0.24, top-1 agreement -0.05 points, unchanged at 98.7% where BF16 is confident), and on one GPU with 2,048-token
chunks +0.19 [-0.27, +0.71] against the same 2-GPU fp16 run (`results/round3b/release/kl_report.md`). Small, but not zero. Chunk size alone changes nothing (-0.05 [-0.21, +0.11]).
`MUSE_HAD8=0` restores the fp16 prefill.

On real prefill traffic the relative error against the fp16 kernel is (median / max): qkv 0.7 / 1.2%, gate 0.5 / 1.0%,
**o_proj 1.5 / 3.7%**, gate_up 0.9 / 1.2%, down 1.2 / 2.2%. The MLP is 82% of the GEMM work, so leaving attention in
fp16 costs 5% of the prefill time.

## Also tried

- **Bigger chunks** (`MNBT=4096`, now what the profiles use; measured here with all five projections): 3.51 / 15.5 s
  (-8%), KV pool -11%, and each chunk blocks other agents twice as long.
- **Part sizes** picked to fill the 82 SMs with whole CUTLASS tiles (768/512/768, 768/768/512, 1152/896): 64K 17.2,
  17.1 and 17.4 s against 16.9 s for 640/768/640. Hiding the all-reduce matters more than the last partial tile wave.
- Profile with all five projections (`results/profile/longdec_had8pf_rank0.md`, 16K): INT8 GEMMs 2.26 s, weight
  expansion 0.26 s, activation rotation 0.12 s, against 3.9 s of fp16 GEMMs before.
