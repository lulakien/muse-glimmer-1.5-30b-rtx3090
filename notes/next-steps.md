# Status after round 3 (2026-12-25): read this first

`general.sh` is the 2-GPU profile (`agent.sh` calls it), `onegpu.sh` the 1-GPU one; both use the overlays of round 3
(`notes/round3.md`). Open, by expected value for coding agents:

1. **More DeepSWE passes.** One pass gave 79 of 113 (69.9%; Meta: 74.1, average of four). Repeat with `keepmsg`, then with
   `MUSE_HAD8=0`, to see where the gap comes from.
2. **Drafter for thinking text.** Tool calls accept ~9 tokens per step, thinking ~3.4, and thinking is most of a turn.
   Training on synthetic or public agent transcripts only.
3. **o_proj in INT8.** It has the largest INT8 error (median 1.5%, max 3.7%) and most of the extra KL. A per-group scale or
   a larger rotation could make the last 5% of prefill time cheap in quality.
4. **Meta's chat template and reused tool-call ids.** If one id appears twice in a chat, the earlier result gets the later tool's name
   (checked on the served template; fix proposed in PR 30 of Meta's Hugging Face repo). Agents normally use unique ids.
5. **1M profile with 1,968-token chunks** (estimate: 16% faster cold prefill at 1M; not run).
6. **Growth of running answers is not reserved** in `prefillsched`'s memory check: very long answers can still push out a
   held prefill on one GPU.
7. **Vision**: images work (`TEXT_ONLY=0`; position grid from vLLM PR #75696, encoder in bf16, because the last MLP reaches ~200,000 and
   fp16 ends at 65,504). Open: video, an image benchmark.

# Older notes

# Round 2 status (2026-12-19 evening) — read this first

Audit round 2 (notes/audit-round2.md) was split over subagents; the owner then cut scope: W4A16 only (W4A8 dropped), no
serial per-change A/B — collect everything and test once. Hand-backs (details in each notes file):
- attention (notes/attention.md): `gqa_attn` (GQA-packed Triton verify/drafter attention on the 39 SWA + 5 drafter
  layers, microbench 2.6-3.0 -> ~0.7 ms/step at >=2K ctx) + `fi_nosync` (FlashInfer spec-decode plan from the host
  upper bound, no seq_lens.cpu() sync). Decode numerics change (not bitwise), prefill unchanged.
- drafter (notes/drafter.md): `draftopt`, env defaults VOCAB(64K)+CTXKV+FC_TP+SKIP_PAD; KPROJ int8 and TAIL opt-in only.
- comms (notes/comms.md): no all-reduce retune (4x256 already best); `hostar2` + MUSE_HOSTPF L2 prefetch (~0.2 ms/step
  est., hints only); `lgreedy` logits shortcut left out (never booted).
- pov round 2 (notes/pov.md): ceAR chunking above cap (bit-identical, env MUSE_POV_CE_CHUNKS=4); FlashInfer split
  opt-in, ~0 gain; MNBT 8192 = -6% TTFT but -31% KV pool + bigger stalls -> keep 2048.
- fusions (notes/fusions.md): nothing bitwise; `mgfuse` stays opt-in, not used.
Combined test: `scripts/combined.sh c1 ...` -> results/combined/c1/ (TP2 + 1-GPU, base vs all-on, quality gates once).

**Outcome (2026-12-19 late):** adopted `gqa_attn` + `draftopt` (CTXKV/FC_TP/SKIP_PAD) in all 4 profiles (c2 gates
pass; step 19.5 -> 17.3 ms at 16K). Rejected: fi_nosync (changes outputs), draft VOCAB (long-ctx AL 6 -> 4),
W4A8 (prefill 31% SLOWER end to end and KL vs BF16 +6% / +20% on code), MNBT 8192, FP8 KV. BF16 KL reference now
exists (data/quality/ref_bf16.npz; default W4A16 KL 0.196, top-1 87.4%, 98.7% where BF16 is confident).
Open next: agentic coding task eval; a real 1M prompt on long1m; vision. Nothing is committed yet.

# Next steps (after round 1, 2026-12-19)

Ranked by expected value for coding agents (long prompts, code-heavy output).

1. **DONE 2026-12-19 (`patches/pov`, notes/pov.md): 16K 6.7 -> 5.2 s, 64K 28.5 -> 22.5 s.** Left: the 2048-token
   chunk cap with spec decode (bigger parts), splitting the 13 FlashInfer global layers too. Original plan:
   **Prefill all-reduce overlap (port of Qwen4's `pov` idea).** 16K cold prefill = 6.5 s: humming GEMMs 3.5 s
   (~112 TFLOPS/GPU, at peak) + host copy-engine all-reduce memcpys ~3.5 s, mostly serialized
   (results/profile/prefill16k_rank0.md). Plan: in a `muse_glimmer.py` overlay, for prefill-sized batches split
   rows into 2 parts; o_proj / MLP / next layer's input norm + qkv are row-independent, only the attention core
   needs all rows. Start part A's all-reduce on the copy engines (hostar_ce `cear.py`, async) while part B computes.
   Expected 16K 6.5 -> ~4 s, 64K cold 29 -> ~17 s.
   API: Qwen4's patches/pov/cear.py `CopyEngineAllReduce.start(x) -> handle` / `finish(handle)` (eager only, so
   prefill qualifies; decode stays on hostll inside CUDA graphs). Per 2048-token chunk: all-reduce ~3.9 ms x2 vs
   ~8.4 ms compute per layer, so 2 parts should hide most of it. MNBT 8192 alone did nothing (64K 29.2 vs 28.6 s).
2. **qkv + attention-gate fusion.** `output_gate_proj` reads the same input as `qkv_proj`; one 4352x6656 GEMM
   instead of 2304x6656 + 2048x6656 (small GEMMs only reach ~500 GB/s). ~0.3-0.5 ms/step.
3. **W4A8 prefill (Meta's trained INT4w/INT8a).** Humming's int8 path was not faster than fp16 at M=8192 on sm_86
   (19.3 vs 19.0 ms); worth a tuning pass (tile configs) since INT8 tensor cores are 2x FP16 on GA102. Needs the
   integer-zp + fractional-correction trick (all offsets are in [-14.7, -0.45], so integer zp fits uint4).
4. **Draft length / adaptive k.** Prose AL ~2.4 at any k; code AL 4.3-5.4. k=7 general, k=10 agent for now.
5. **Long context.** KV pool ~1.06M tokens (BF16) with the drafter at util 0.92 -> a `long1m` profile
   (MAXLEN 1M, maybe util 0.95, FP8 KV if needed). Needles 3/3 at 250K in fp16 so far.
6. **Vision.** Checkpoint includes the dequantized PTQ vision tower; the image lacks `use_ij_pos_encoding`
   (vLLM PR #75696). Text-only until ported.
7. **Quality gate vs BF16.** BF16 reference is downloading; teacher-forced KL of the served model vs BF16 (vLLM
   with CPU offload, or HF on CPU for a small set). Agentic coding eval (tool calls, multi-turn) like the Mistral
   project's taskeval.
