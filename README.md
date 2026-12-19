# Muse Glimmer 1.5 30B on RTX 3090 (1 or 2 GPUs, sm_86): a vLLM recipe for consumer Ampere GPUs

Serve Meta's [`Muse-Glimmer-1.5-30B`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) (dense 30B, 1M
context) on **one RTX 3090** (196K context) or **two** with vLLM tensor parallelism (262K-1M context): PCIe only, no
NVLink, no P2P, power-capped at 280 W. The overlays target sm_86 (GeForce/RTX Ampere); only the 3090 is tested.

The BF16 checkpoint (56 GB) does not fit 2x 24 GB. Meta also ships a quantization-aware-distilled INT4 build, and this
recipe serves **Meta's exact INT4 codes**, converted losslessly to vLLM's `humming` W4A16 format (no re-quantization:
Meta reports +3.1-3.7% perplexity for re-quantizing at smaller groups). The pinned vLLM image already knows the model;
this repo adds file overlays (mounted read-only over that image, nothing rebuilt) that make it fast on sm_86, the
launchers, the benchmark harness behind every number below, and the raw results. **No model weights are included**;
[`quant/`](quant/) converts Meta's checkpoint in a few minutes.

## What precision you are running

| part | in Meta's INT4 checkpoint | how this recipe serves it |
|---|---|---|
| all decoder linears (q/k/v, output gate, o, gate/up/down) | INT4 asymmetric, group 256, fp16 scale + fp16 fractional zero point (QAD-trained) | the same codes and scales, bit for bit (`tests/verify_conversion.py`), humming W4A16 kernels |
| lm_head and token embedding | INT4, same format | INT4 too (`lmhead4`, `embed4` overlays; the embedding dequantizes only the looked-up rows) |
| activations | INT8 per token (Meta's training format) | **fp16**. KL against Meta's BF16 model is lower with fp16 activations than with INT8 (W4A8 measured: [REPORT.md 3b](REPORT.md#3b-round-2-audit-follow-ups-tested-together-once)) |
| DFlash-2 drafter (Meta's INT4 assistant, 5 layers) | INT4 | the same codes; draft proposals only, the target verifies every token |
| vision tower | INT8 PTQ | dequantized and loaded, but untested (text only) |
| KV cache | | fp16 (1.5M-token pool on 2 GPUs, 266K on 1 GPU) |

Quality checks ([REPORT.md section 5](REPORT.md#5-correctness)):
- Teacher-forced **KL vs Meta's BF16 model** on a 294K-token corpus (public code, diffs, prose, multi-turn agentic
  coding transcripts): top-1 agreement 98.7% where BF16 is confident (top-1 p >= 0.9), 87.4% over all positions;
  on public text the INT4 weights cost +0.9-5% perplexity. Every serving optimization moves logprobs by <= 0.007.
- NLL on 6 fixed texts: 0.9409 as served (bf16 activations: 0.9419).
- Planted needles found 3/3 at 16K, 64K and 128K on 2 GPUs (250K before round 2), and at 1M (999,700 tokens) on `long1m`; tool-call streaming and
  non-streaming outputs match; the round-2 overlays leave greedy decoding token-identical on 8/8 prompts (2 GPUs).

That is a regression gate, not a task evaluation: agentic coding quality has not been benchmarked.

## Results

| | stock vLLM (W4A16, no spec) | **`launch/general.sh`** | **`launch/agent.sh`** | `launch/onegpu.sh` (1 GPU) |
|---|---|---|---|---|
| decode, 1 stream, prose / code (greedy, tok/s) | 68 / 68 | **144 / 269** | 134 / 271 | 103 / 191 |
| decode, 1 stream, prose / code (sampled) | 68 / 68 | 134 / 258-270 | 123 / 270 | 100 / 203 |
| 4 streams aggregate, prose / code (greedy) | | 312 / 540 | 271 / 477 | 251 / 420 |
| warm agent-turn decode after 16K / 64K / 131K | | 311-340 / 290-323 / 306 | **327-377 / 290-338 / 335** | 226-241 / 202 / - |
| cold TTFT 16K / 64K / 131K (s) | - | 5.2 / 22.6 / 50.8 | 5.2 / 22.6 / 50.9 | 9.0 / 39.1 / - |
| warm agent-turn TTFT 16K / 64K (s, prefix hit) | | 0.27 / 0.32 | 0.27 / 0.32 | 0.35 / 0.45 |
| KV pool (tokens) | 1.52M (no drafter) | 1.50M | 1.46M | 266K |

- **general**: DFlash-2 with 7 draft tokens, 262K max context. Best all-round.
- **agent**: the same with 10 draft tokens: faster on agent streams (code-like output with high acceptance: 6-7
  tokens per step after a long prompt, 8+ at short context), slightly slower on prose and at 4 streams.
- **long1m**: general with 1,048,576 max context (KV pool 1.72M tokens, 2 sequences). A 999,700-token prompt:
  needles 3/3, cold prefill 971 s (~1,030 tok/s), the next agent turn at 1M 1.6 s to first token, decode at 1M
  depth 196 tok/s (acceptance 5.1) ([`results/long1m_probe`](results/long1m_probe)).
- **onegpu**: one 3090 (GPU 0, port 8031), 196K max context, 4 sequences; the other card stays free.
- Single-stream speculative numbers move ±10-15% from run to run with acceptance length (sampled runs more).

**Several agents at once** (`bench/multi_agent.py`, [`results/multi64`](results/multi64), `agent` profile): each agent
starts from a cold 64K repository prompt, then 4 turns that each add an 8K-token tool result and get a 256-token answer.

| | 1 agent | 5 agents (started 3 s apart) |
|---|---|---|
| cold 64K first turn, time to first token | 22 s | 23 / 42 / 62 / 81 / 101 s (prefills run one after another) |
| follow-up turn (+8K tokens), time to first token | 3.4-3.7 s | median 6.2 s once all are loaded (3.9-9.3 s) |
| decode per agent during follow-ups | 182-314 tok/s | 11-40 tok/s (median 19); 86 tok/s once the others finish |
| needles (3 per agent) | 3/3 | 3/3 for every agent |
| peak KV use | 8% | 35% of 1.46M tokens |

Memory is not the limit; compute is. Prefill runs in 2,048-token chunks of ~0.7 s each at 64K+ depth, and every
other agent's decode advances only once per chunk, so with five agents adding 8K-token tool results the GPUs spend
most of the time prefilling (~2.5K tok/s aggregate, the same rate as one agent). Agents that mostly decode (long
answers, small tool results) share the GPUs much better: 4 short streams reach 477-540 tok/s combined.

Raw data: [`results/combined/c2`](results/combined/c2) (general and 1-GPU, same-window A/B against the previous
overlay set), [`results/final_agent`](results/final_agent), [`results/long1m_probe`](results/long1m_probe), [`results/multi64`](results/multi64); index in
[`results/README.md`](results/README.md).

## Quick start

Requirements: 2x (or 1x) 24 GB NVIDIA Ampere GPUs (tested: RTX 3090), Docker with the NVIDIA Container Toolkit,
~35 GB of disk (Meta's INT4 checkpoint and drafter, 17 GB, plus the converted copies), and at least 24 GB of free host
RAM at launch (`MIN_HOST_GIB`).

1. Download Meta's checkpoints at the pinned revisions (`MODELS=~/data/models` by default; set `HF_TOKEN` if the
   repos ask for one):
   ```bash
   scripts/fetch.sh
   ```
2. Convert them (CPU only, a few minutes; runs inside the pinned image):
   ```bash
   I=vllm/vllm-openai@sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286
   R="docker run --rm --user $(id -u):$(id -g) -e HOME=/tmp -v $PWD/quant:/q:ro -v $HOME/data/models:/m --entrypoint python3 $I -I"
   $R /q/convert_humming.py --src /m/muse-glimmer-1.5-30b-int4 --out /m/muse-glimmer-1.5-30b-w4a16 --vision int4src
   $R /q/make_lmhead4.py /m/muse-glimmer-1.5-30b-int4 /m/muse-glimmer-1.5-30b-w4a16 /m/muse-glimmer-1.5-30b-w4a16-lmh4-emb4 --embed
   $R /q/convert_humming.py --src /m/muse-glimmer-1.5-30b-int4-assistant --out /m/muse-glimmer-1.5-30b-dflash2-w4a16 --extra-skip kernel_projection,hidden_projection
   ```
   `make_lmhead4.py` hard-links the unchanged shards of the first conversion.
3. Start a profile (pulls the pinned image on first use):
   ```bash
   launch/general.sh        # or launch/agent.sh, launch/long1m.sh, launch/onegpu.sh
   docker logs -f muse-glimmer    # ready in ~60-80 s (muse-glimmer-1gpu for onegpu)
   ```
   The OpenAI-compatible API is on `http://127.0.0.1:8030/v1` (1 GPU: `:8031`), model name `muse-glimmer-1.5-30b`,
   tool and reasoning parsers `muse_glimmer`. Reasoning effort: `"chat_template_kwargs": {"reasoning_effort":
   "low|medium|high|xhigh"}` (default xhigh). Meta's sampling defaults: temperature 1.0, top_p 0.95, top_k 64. Stop with
   `launch/stop.sh` (`NAME=muse-glimmer-1gpu launch/stop.sh` for the 1-GPU server). Paths, ports and every other knob
   are switches in the `launch/serve.sh` header (`MODEL_DIR`, `DRAFT_DIR`, `PORT`, `GPUS`, `MAXLEN`, `OVERLAYS`, ...).

## Reproduce the numbers

```bash
PROFILE=general scripts/fullsuite.sh mylabel ""     # boots the profile, runs bench/run_suite.sh into results/mylabel
scripts/combined.sh myrun gqa_attn,draftopt gqa_attn,draftopt   # same-window A/B: previous overlay set vs + extras, TP2 and 1 GPU
```

[`bench/`](bench/README.md) is a stdlib-only client harness: decode at 1 and 4 streams, agent streams with cold and
warm turns up to 262K, needles, NLL, tool-call parity, greedy and logprob comparisons, teacher-forced KL against the
BF16 reference (`bench/kl_ref.py`, [notes/quality.md](notes/quality.md)), 1 Hz telemetry.
Check the GEMM rate first if you compare prefill numbers (see [gpu-unlock](#gpu-unlock)).

## What is in the recipe

Each overlay is a folder under [`patches/`](patches/README.md), selected with `OVERLAYS=` and switched by its `env`
file. In the profiles:

| overlay | what it does | numerics |
|---|---|---|
| `lmhead4`, `embed4` | INT4 lm_head (humming GEMM) and INT4 embedding lookup, Meta's trained codes; frees ~1 GB per GPU | the trained INT4 values |
| `hostar_ce` + `hostll` | TP2 all-reduce without P2P: mapped host memory with a flag-in-word low-latency path for decode, DMA copy engines for prefill sizes (from the Qwen4 recipe) | bit-exact vs NCCL |
| `pov` | prefill all-reduce overlap: chunks >= 1,024 tokens run as 3 row parts, each part's all-reduce hides behind the next part's compute, attention split per part on the sliding-window layers | summation order |
| `gqa_attn` | GQA-packed Triton paged attention for spec-verify and drafter queries on the 39 sliding-window + 5 drafter layers (FlashAttention-2 re-reads the KV per query head there) | summation order |
| `draftopt` | drafter trims: context K/V GEMM over the K/V rows only, column-parallel fc, skip null-slot prefill rows | drafter only, target exact |

Plus `ATTN=fi_global`: FlashInfer on the 13 global (NoPE, full-context) layers, FlashAttention-2 elsewhere
(128K decode 92 -> 206 tok/s). What was measured, tried and rejected (W4A8 prefill, FP8 KV, a trimmed draft
vocabulary, FlashInfer without the per-step sync, bigger prefill chunks, fused norms) is in [REPORT.md](REPORT.md)
and [`notes/`](notes/).

## Roadmap / help wanted

| # | item | expected effect | status |
|---|---|---|---|
| 1 | agentic coding task eval (multi-turn tool use) against the BF16 model | quality beyond the regression gate | open |
| 2 | vision: the image lacks `use_ij_pos_encoding` (vLLM PR #75696) | image input | open |
| 3 | decode GEMMs: the small q/k/v/gate/o projections reach ~500 GB/s of ~820; qkv+gate fusion (`patches/mgfuse`, not bitwise yet) | ~0.3-0.5 ms/step | open |
| 4 | prefill is compute-bound (~112 TFLOPS/GPU in the GEMMs); W4A8 was slower end to end here | | open |
| 5 | numbers on other cards (3090 Ti, A5000, A6000, 4090), NVLink pairs, stock cards without gpu-unlock | coverage | **help wanted** |

## Test machine

| | |
|---|---|
| GPUs | 2x NVIDIA GeForce RTX 3090 24 GB, power limit 280 W each (stock 350 W) |
| GPU links | PCIe 4.0 x8 / x8, no NVLink, no P2P |
| GPU firmware mod | [gpu-unlock](https://github.com/Zagitta/gpu-unlock) active on both cards (see below) |
| CPU / RAM | AMD Ryzen 7 9700X, 64 GB DDR5 (59 GB usable) |
| OS | CachyOS, Linux 7.3.9-2-cachyos, NVIDIA driver 620.85.02 |
| container | Docker 29.10.2, NVIDIA Container Toolkit |
| image | `vllm/vllm-openai` @ `sha256:63a160da...` (vLLM 0.1.dev26393+gf247de72b with `muse_glimmer`, DFlash2 and humming-kernels 0.1.20), pinned in `launch/image.env` |
| model | `meta-models/Muse-Glimmer-1.5-30B-INT4` @ `a40eef9` and `-INT4-assistant` @ `1966a87` (BF16 reference @ `4bc2b40`), Apache-2.0 |

### gpu-unlock

GeForce Ampere cards run FP16/BF16 tensor-core math with FP32 accumulation at half rate. Zagitta's
[gpu-unlock](https://github.com/Zagitta/gpu-unlock) kernel module lifts that limit. Prefill uses exactly that math, so
**the prefill numbers above depend on it**; decode is memory-bound and does not change. It is third-party software
that reprograms the GPU: read its README first.

## Limitations and known issues

- **Tied to one image build.** Every overlay replaces a whole file (or hooks a class) of the pinned build. Pull by
  digest; a newer image will need the overlays rebased. Each overlay's `stock.diff` shows its change.
- **Tested only on RTX 3090 (sm_86).**
- **Not bit-deterministic across configurations**: changing the overlay set, the draft length or the GPU count can
  flip greedy choices at exact near-ties (two candidate tokens within ~0.005 logprob). Identical requests on the same
  configuration give identical greedy outputs.
- **The Rust frontend is off** (`RUST_FE=0`): it has no `muse_glimmer` tool/reasoning profile.
- **Prefill is compute-bound** and slows with a lower power cap; cold 64K takes ~22.5 s on 2 GPUs and a cold 1M prompt ~16 min (warm turns on a cached prefix stay ~1-2 s).
- **NVLink is not used**: the all-reduces go through pinned host memory and the copy engines.
- **Vision is untested.**
- **The first boot compiles kernels** (~1-2 min, cached under `~/.cache/muse-glimmer`).

## Layout

```
launch/      serve.sh (all switches in its header), general.sh, agent.sh, long1m.sh, onegpu.sh, stop.sh, image.env
patches/     the overlays (README.md lists them); each has mounts.txt, env, stock.sha256/stock.diff where it replaces a file
quant/       convert_humming.py (Meta INT4 -> humming W4A16, lossless), make_lmhead4.py (INT4 lm_head/embedding variant)
bench/       stdlib benchmark harness (README.md lists the scripts), kl_ref.py (KL vs the BF16 reference)
scripts/     fetch.sh, fullsuite.sh, combined.sh (same-window A/B), bisect_al.sh, test_1m.sh, profiling, quality/
tests/       conversion checks (nibble order, bit-exact codes), layer benchmarks, W4A8 kernel tests
results/     raw JSON per configuration (README.md is the index); profile/ has trace summaries
notes/       engineering notes per topic (decisions, pov, attention, drafter, comms, fusions, quality, w4a8)
meta/        config, index, chat template and model cards of Meta's repos at the pinned revisions
REPORT.md    the long write-up: decisions, every measurement, what was rejected
```

## Contributing

Benchmark reports from other cards, bug reports, ideas and patches are welcome: see [CONTRIBUTING.md](CONTRIBUTING.md)
and the issue templates.

## License

Apache-2.0 ([`LICENSE`](LICENSE)). Overlay files under `patches/` that replace vLLM or humming-kernels source files
are modified copies of those projects (both Apache-2.0). The model is Meta's (Apache-2.0, plus the Muse Glimmer 1.5
Usage Policy referenced in its model card); no weights are distributed here.
