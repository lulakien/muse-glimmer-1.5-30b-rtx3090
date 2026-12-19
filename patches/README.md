# Overlays

Each folder is one overlay. `launch/serve.sh` mounts the files listed in its `mounts.txt` read-only over the pinned
image (`launch/image.env`) and passes its `env` file to the container. Select overlays with `OVERLAYS=a,b,c`. When two
overlays mount the same path, the later one in the list wins, so the order in the profiles matters. Overlays that
replace an image file keep `stock.sha256` (the file they replace) and `stock.diff` (the change); hook-style overlays
add a `.pth` file that wraps a vLLM class at import time and replace nothing. Most folders have standalone tests.

Overlays fit one exact image build. They will not apply to another vLLM build without a rebase.

## In the profiles

`general.sh`, `agent.sh`, `long1m.sh`: `hostar_ce,hostll,lmhead4,embed4,pov,gqa_attn,draftopt`.
`onegpu.sh`: `lmhead4,embed4,gqa_attn,draftopt`.

| overlay | what it does | numerics |
|---|---|---|
| `hostar_ce` | TP2 all-reduce through mapped host memory and the DMA copy engines; `VLLM_CE_ALLGATHER=1` sends the eager target-logits all-gather through the copy engines too (from the Qwen4 recipe) | bit-exact vs NCCL |
| `hostll` | flag-in-word low-latency all-reduce for small messages; list after `hostar_ce` (replaces its `hostar.py`) | bit-exact |
| `lmhead4` | humming quant method accepts the INT4 lm_head (`lm_head_quantized`) and the INT4 embedding (`embed_quantized`, `Int4EmbeddingMethod`) of the `-lmh4-emb4` checkpoint | Meta's trained INT4 values |
| `embed4` | `muse_glimmer.py` passes `quant_config` to the token embedding (only change) | as above |
| `pov` | prefill all-reduce overlap: eager prefill chunks >= `MUSE_POV_MIN_TOKENS` (1,024) run as `MUSE_POV_SPLITS` (3) row parts; each part's o_proj/down_proj all-reduce runs on the copy engines while the next part computes; `MUSE_POV_ATTN_SPLIT=1` also splits KV write + attention on the 39 FlashAttention layers; `MUSE_POV_CE_CHUNKS` chunks above-cap all-reduces; replaces `hostar_ce`'s `cear.py` (list after it); hooks `MuseGlimmerForCausalLM.forward` (`notes/pov.md`) | summation order (decode untouched) |
| `gqa_attn` | GQA-packed Triton paged attention for batches with `max_query_len <= 16` (spec verify, drafter) on FlashAttention layers: all query tokens x heads of one KV head in one tile, KV split on the device, CUDA-graph safe; hooks `FlashAttentionImpl.forward` (`MUSE_GQA_ATTN`, `MUSE_GQA_KINDS`; `notes/attention.md`) | summation order |
| `draftopt` | DFlash-2 drafter options, each an env switch: `MUSE_DRAFT_CTXKV` (context K/V GEMM over the K/V rows only), `MUSE_DRAFT_FC_TP` (column-parallel fc), `MUSE_DRAFT_SKIP_PAD` (skip null-slot prefill rows) on; `MUSE_DRAFT_VOCAB` (draft lm_head over the 64K most frequent ids: long-context acceptance 6 -> 4, rejected), `MUSE_DRAFT_KPROJ`, `MUSE_DRAFT_TAIL` opt-in (`notes/drafter.md`) | drafter only, target exact |

## Optional / not adopted

| overlay | what it does | why not default |
|---|---|---|
| `fi_nosync` | FlashInfer spec-decode plan from the host upper bound of the sequence lengths (no per-step `seq_lens.cpu()` sync) | changed greedy outputs on 6/8 prompts (logprob shifts up to 0.58) for +3-5% |
| `hostar2` | superset of `hostll`: pipelined all-reduce variants (`HOSTAR_PIPE`) and per-call-site L2 prefetch of the next GEMM's weights (`MUSE_HOSTPF`, `HOSTAR_PF_BLOCKS`) (`notes/comms.md`) | prefetch ~0.1 ms/step, inside noise; pipelining slower |
| `lgreedy` | greedy sampling from per-rank local maxima instead of the full logits all-gather | unit-tested only, ~0.2 ms/step, greedy only |
| `mgfuse` | fused sandwich norms and a fused qkv + output-gate GEMM (`MUSE_FUSE_*`, all off) (`notes/fusions.md`) | not bitwise; never server-tested |
| `w4a8` | INT8-activation prefill on Meta's spec (own quantizer, humming int8 kernel reading the fp16 weight layout, fractional zero-point correction); decode untouched (`notes/w4a8.md`) | cold prefill 31% slower end to end, KL vs BF16 +6% (+20% on code) |
| `hostar` | the plain host all-reduce (superseded by `hostar_ce` + `hostll`) | |
