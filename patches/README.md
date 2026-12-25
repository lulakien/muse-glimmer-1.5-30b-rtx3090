# Overlays

Each folder is one overlay. `launch/serve.sh` mounts the files listed in its `mounts.txt` read-only over the pinned
image (`launch/image.env`) and passes its `env` file to the container. Select overlays with `OVERLAYS=a,b,c`. When two
overlays mount the same path, the later one in the list wins, so the order in the profiles matters. Overlays that
replace an image file keep `stock.sha256` (the file they replace) and `stock.diff` (the change); hook-style overlays
add a `.pth` file that wraps a vLLM class at import time and replace nothing. Most folders have standalone tests.

Overlays fit one exact image build. They will not apply to another vLLM build without a rebase.

## In the profiles

`general.sh`, `agent.sh`, `long1m.sh`: `hostar_ce,hostll,hostp7,lmhead4,embed4,mgfuse,pov,gqa_attn,draftopt,had8,tiles,adaptk,segtok,prefillsched,keepans,sampdraft,keepmsg`.
`onegpu.sh`: the same without the all-reduce overlays (`hostar_ce,hostll,hostp7`); `pov` runs there in one part, only to carry the INT8 prefill.

| overlay | what it does | numerics |
|---|---|---|
| `hostar_ce` | TP2 all-reduce through mapped host memory and the DMA copy engines; `VLLM_CE_ALLGATHER=1` sends the eager target-logits all-gather through the copy engines too (from the Qwen4 recipe); host path up to `VLLM_HOST_ALLREDUCE_MAX_BYTES` | bit-exact vs NCCL |
| `hostll` | flag-in-word low-latency all-reduce for small messages; list after `hostar_ce` (replaces its `hostar.py`) | bit-exact |
| `lmhead4` | humming quant method accepts the INT4 lm_head (`lm_head_quantized`) and the INT4 embedding (`embed_quantized`, `Int4EmbeddingMethod`) of the `-lmh4-emb4` checkpoint | Meta's trained INT4 values |
| `embed4` | `muse_glimmer.py` passes `quant_config` to the token embedding (only change) | as above |
| `pov` | prefill all-reduce overlap: eager prefill chunks >= `MUSE_POV_MIN_TOKENS` (129) run as `MUSE_POV_SPLITS` (2) row parts; each part's o_proj/down_proj all-reduce runs on the copy engines while the next part computes; `MUSE_POV_ATTN_SPLIT=1` also splits KV write + attention on the 39 FlashAttention layers; `MUSE_POV_CE_CHUNKS` chunks above-cap all-reduces; `MUSE_POV_LAST_ROW=1` runs the last layer's attention output and MLP only for the rows that need logits; `MUSE_POV_SKIP_LAST=1` skips the last layer's attention output and MLP on chunks that do not finish a prompt (only its KV is needed); replaces `hostar_ce`'s `cear.py` (list after it); hooks `MuseGlimmerForCausalLM.forward` (`notes/pov.md`) | summation order, in steps with a chunk that large (spec-verify rows in the same step included); decode-only steps untouched |
| `had8` | INT8 prefill GEMMs inside `pov`'s prefill forward: weights (from the packed INT4 codes, exact integer transform) and activations rotated by a 128-point Hadamard, then an INT8 GEMM: vLLM's CUTLASS kernel, or from 1,024 rows on our own tile of it (`had8_gemm.cu`, identical bits, checked at boot); MLP projections only by default (`MUSE_HAD8_ROLES`); no second weight copy, 190 MiB scratch per GPU; every weight checked against the fp16 kernel at boot, refuses to start on a mismatch or unsupported weights (`notes/had8.md`; idea from kats1123, issue 1) | ~1% relative error per GEMM, KL vs BF16 +0.5% (195.9 -> 197.0 x1e-3); decode-only steps untouched, spec-verify rows that share a step with a prefill chunk of >= 512 tokens also run INT8 |
| `hostp7` | packed two-way all-reduce for decode messages (adds a kernel to `hostll`'s `hostar.py`; list after both): both directions share full PCIe packets, 8 rows 22.8 -> 16.4 us, 32 rows 71 -> 51 us, 64 rows 136 -> 95 us; takes everything up to 100 rows (128 inside CUDA graphs), the copy engines the rest | bit-exact vs NCCL (sweep and a 7.3M-call soak: `test_p7.py`, `results/hostp7`) |
| `tiles` | swaps measured tile shapes into humming's sm_86 tuning table for decode-sized GEMMs (at most 96 rows); `muse_tiles.json` comes from the sweep next to it, keyed by per-GPU matrix shape | same fp32 accumulation, other summation order; error vs fp32 within 2.4% of humming's own tile, mostly smaller |
| `mgfuse` | the q/k/v and output-gate projections read the same input: one fused GEMM instead of two (`MUSE_FUSE_QKVG=1`; its tile comes from `tiles`), -0.3 to -0.5 ms per step with several streams; its other fusions stay off (`notes/fusions.md`) | summation order, fewer fp16 roundings |
| `adaptk` | draft length per step: decayed acceptance per request and a measured step-time table pick K from 3/7/11/15 (K+1 rows per stream land on the GEMM kernels' 16-row steps); in-boot A/B switch `MUSE_ADAPTK_MODEFILE` (`tests/adaptk_*.py`, `scripts/adaptk_ab.sh`) | target verifies every token; batch shape changes rounding |
| `sampdraft` | for requests with temperature > 0 the drafter samples its drafts (sharpened, `MUSE_DRAFT_TEMP_SCALE`) and the target verifies them as a block (`DRAFT_SAMPLE=block` in `launch/serve.sh`): thinking text at Meta's temperature 1.0 gets 25% more tokens per step, tool calls ~4%; temperature 0 keeps the same drafts | same output distribution: 1M-request tests against exact enumeration per setting (`test_exact.py`), both GPUs draw identical drafts (`ab.sh ranks`) |
| `segtok` | tokenizes a chat prompt one message at a time and caches the pieces: 65K tokens 139 -> 14 ms on every warm turn | same token ids (`test_segtok.py`; `MUSE_SEGTOK_CHECK=1` compares every request) |
| `prefillsched` | which prefill chunk runs, and when, while others decode: shortest remaining prefill first (a longer one is held only if the KV pool has room for both), and a fixed number of decode steps after every chunk (vLLM drops its own interval whenever a request waits) | scheduling only |
| `keepans` | the next agent turn reuses the KV of the previous answer (stock re-prefills it); window tails of outdated turns are evicted first, so idle agents stay cached longer; the date in the system prompt stays fixed per conversation (stock: every conversation goes cold at midnight UTC) | reused KV comes from decode (fp16) instead of a prefill |
| `keepmsg` | the API server returns everything the model wrote: `to=commentary` status lines before a tool call as content (`MUSE_KEEPMSG`), and string tool arguments as strings (`MUSE_KEEPSTR`; stock turns JSON file content into an object). vLLM's `muse` parsers do the same but take ~270 ms to set up per request. Test: `test_keepmsg.py` (CPU) | text returned to the client only |
| `gqa_attn` | GQA-packed Triton paged attention for batches with `max_query_len <= MUSE_GQA_QMAX` (128; 64 on one GPU): spec verify, drafter and short prefills, on FlashAttention layers: all query tokens x heads of one KV head in one tile, KV split on the device, CUDA-graph safe; hooks `FlashAttentionImpl.forward` (`MUSE_GQA_ATTN`, `MUSE_GQA_KINDS`; `notes/attention.md`) | summation order |
| `draftopt` | DFlash-2 drafter options, each an env switch (written for Meta's INT4 drafter; `MUSE_DRAFT_CTXKV` turns itself off for drafters with extra scale tensors such as NVFP4): `MUSE_DRAFT_CTXKV` (context K/V GEMM over the K/V rows only), `MUSE_DRAFT_FC_TP` (column-parallel fc), `MUSE_DRAFT_SKIP_PAD` (skip null-slot prefill rows) on; `MUSE_DRAFT_KWIDTH` (set by `adaptk`: the drafter runs only as wide as the chosen draft length, one CUDA-graph set per length, -2 ms per step with 4 streams); `MUSE_DRAFT_VOCAB` (draft lm_head over the 64K most frequent ids: long-context acceptance 6 -> 4, rejected), `MUSE_DRAFT_KPROJ`, `MUSE_DRAFT_TAIL` opt-in (`notes/drafter.md`); `MUSE_DRAFT_RESID_DIV` (16: fp16 overflow made ~1.5% of the draft steps NaN) | drafter only, target exact (sampled output too since the NaN fix, `tests/impossible_tokens.py`) |

## Optional / not adopted

| overlay | what it does | why not default |
|---|---|---|
| `fi_nosync` | FlashInfer spec-decode plan from the host upper bound of the sequence lengths (no per-step `seq_lens.cpu()` sync) | changed greedy outputs on 6/8 prompts (logprob shifts up to 0.58) for +3-5% |
| `hostar2` | superset of `hostll`: pipelined all-reduce variants (`HOSTAR_PIPE`) and per-call-site L2 prefetch of the next GEMM's weights (`MUSE_HOSTPF`, `HOSTAR_PF_BLOCKS`) (`notes/comms.md`) | prefetch ~0.1 ms/step, inside noise; pipelining slower |
| `lgreedy` | greedy sampling from per-rank local maxima instead of the full logits all-gather | unit-tested only, ~0.2 ms/step, greedy only |
| `w4a8` | INT8-activation prefill on Meta's spec (own quantizer, humming int8 kernel reading the fp16 weight layout, fractional zero-point correction); decode untouched (`notes/w4a8.md`) | cold prefill 31% slower end to end, KL vs BF16 +6% (+20% on code); replaced by `had8` |
| `hostar` | the plain host all-reduce (superseded by `hostar_ce` + `hostll`) | |
