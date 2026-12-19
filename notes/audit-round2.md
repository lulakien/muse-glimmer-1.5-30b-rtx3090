# Round-2 audit (pasted by the user 2026-12-19; written by another model from traces, without instructions)

Treat as leads, not facts. Main agent spot-checks so far: (1) FlashInfer `seq_lens.cpu()` sync with spec tokens —
TRUE (flashinfer.py ~1947); (2) 2048-token chunk = OPENAI_API_SERVER default, not a spec-decode cap — TRUE; MNBT
8192 was only tested before pov — TRUE; (3) hostll L2 prefetch coded but off — TRUE; (4) FA2 on SWA layers at
128K: 968 calls x 66.6 us (44/step = 2.93 ms/step) vs 14.8 us at short context — TRUE.
User instruction after pasting: **prioritize quality.**

| # | lead | est. |
|---|---|---|
| 1 | FA2 on 39 SWA + 5 drafter layers slows at >=2K ctx (no GQA packing for multi-token verify); FlashInfer would be 4x faster there but its `seq_lens.cpu()` sync (spec decode) + 4 separate metadata builds (3 identical SWA KV groups + 1 global) add ~1.1 ms CPU and a 1.9-3.0 ms GPU idle bubble. Fix: dedupe SWA builds, plan without sync (GPU-side / upper bound), or a GPU-only GQA-packed paged decode kernel. | -2.0 to -3.1 ms/step at >=2K |
| 2 | W4A8 prefill mis-rejected: the layer bench's fp32 correction (`gs @ corr`, materializing fp32 tensors) cost ~6.1 ms; humming's int8 kernel alone ~13.2 ms vs fp16 19.1 ms at M=8192. Fuse the correction (group-sum + [M,26]@[26,N] addmm), tune sm_86 int8 tiles, W4A8 for prefill only. | -30-40% cold prefill |
| 3 | 280 W power cap throttles prefill clocks (1590 MHz median TP2, 1410 MHz 1-GPU) | +10-20% prefill at 330-350 W |
| 4 | hostll LL cap 16 KB never fires for spec decode (k=7: 106 KB, k=10: 146 KB); hostar uses default 4 blocks; L2 prefetch (HOSTAR_PF_BLOCKS) unused; Inductor sandwich norms run at grid=(8,) (7.8-8.4 us x 104 = 0.83 ms/step) | -0.7 to -1.2 ms/step |
| 5 | qkv_proj + output_gate_proj read the same input: fuse to one [4352,6656] GEMM (~0.47 ms/step); QK-norm + q-scale + RoPE + KV-cache write = 4 kernels (one at grid=(1,1,1)) -> 1 (~0.25-0.30 ms/step) | -0.70-0.80 ms/step |
| 6 | Drafter: kernel_projection [1664,6656] x10 unquantized + replicated (221 MB/step, ~0.33 ms); full 202K-vocab draft lm_head 405 us (prune like Qwen4 draftw8); fc replicated (144 us; shard) | -0.5-0.6 ms/step |
| 7 | Target logits all-gather of [8, 101024] fp16 per rank (~0.25-0.32 ms/step); local top-1/top-k + tiny gather is exact for greedy / top_k<=64 without logprobs | -0.25-0.30 ms/step |
| 8 | DFlash-2 precomputes SWA-2048 context K/V for every prefill chunk; chunks fully outside the last 2048 tokens could skip it | -0.45 s at 64K, -0.9 s at 128K |
| 9 | Re-test MNBT 4096/6144/8192 with pov; split the 13 global (FlashInfer) layers in pov too | -5-8% cold prefill |
| 10 | FP8 KV (KV=fp8): halves global KV reads at long context, 2x pool | -1.3 ms/step at 262K, -4-5 ms at 1M |
