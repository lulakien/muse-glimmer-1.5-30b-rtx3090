# Muse Glimmer 1.5 30B on RTX 3090 (1 or 2 GPUs, sm_86): a vLLM recipe for consumer Ampere GPUs

Serve Meta's [`Muse-Glimmer-1.5-30B`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) (dense 30B, 1M
context) on **one RTX 3090** (262K context) or **two** with vLLM tensor parallelism (262K-1M context): PCIe only, no
NVLink, no P2P, power-capped at 280 W. The overlays target sm_86 (GeForce/RTX Ampere); only the 3090 is tested.

It is tuned for coding agents: long prompts, many short turns, thinking and tool calls at Meta's default temperature of 1.

| at a glance | 2x RTX 3090 | 1x RTX 3090 |
|---|---|---|
| agent at temperature 1: thinking / tool calls | 207 / 576 tok/s | 140 / 368 tok/s |
| 1,000 new tokens on a cached 16K chat, time to first token | 0.27 s | 0.48 s |
| cold 64K prompt, time to first token | 15.8 s | 29.3 s |
| longest context / KV pool | 262K / 1.37M tokens (`long1m`: 1M / 1.67M) | 262K / 353K tokens |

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
| activations | INT8 per token (Meta's training format) | **fp16**, except that prefill steps of 512+ tokens run the MLP projections in INT8 after a Hadamard rotation (+0.5% KL, `EXTRA_ENV=-e,MUSE_HAD8=0` turns it off). Plain INT8 activations cost +6% ([notes/w4a8.md](notes/w4a8.md)) |
| DFlash-2 drafter (Meta's INT4 assistant, 5 layers) | INT4 | the same codes; draft proposals only: the target verifies every token, and sampled output keeps the target's exact distribution |
| vision tower | INT4 / INT8 PTQ | dequantized to **bf16**, off by default: `TEXT_ONLY=0` turns images on (video untested) |
| KV cache | | fp16 (1.37M-token pool on 2 GPUs, 353K on 1 GPU) |

Quality checks ([REPORT.md section 5](REPORT.md#5-correctness)):
- Teacher-forced **KL vs Meta's BF16 model** on a 294K-token corpus (public code, diffs, prose, multi-turn agentic
  coding transcripts): top-1 agreement 98.7% where BF16 is confident (top-1 p >= 0.9), 87.4% over all positions. On public
  text the INT4 weights cost +0.9-5% perplexity.
- INT8 prefill is the only change with a measurable cost: KL 195.9e-3 -> 197.0e-3 on 2 GPUs (+0.5%, 95% interval +0.3 to
  +0.7%); on one GPU +0.1% (interval includes 0; measured a day before the last changes).
- NLL on 6 fixed texts: 0.9409 as served (bf16 activations: 0.9419).
- Planted needles found 3/3 at 16K, 64K and 128K on 2 GPUs, at 16K, 64K and 250K on 1 GPU, and at 1M on `long1m`; tool-call streaming and non-streaming outputs match.
- Greedy text against the 2026-12-20 version: identical on 5 of 8 prompts (2 GPUs). At each split the old and the new
  token are close: 0.01, 0.03 and 0.11 logprob apart.

**DeepSWE v1.1** (113 long coding tasks, `mini-swe-agent`, reasoning effort xhigh, Meta's sampling): **79 solved, 69.9%**. Meta
reports 74.1, the average of four passes, for the same setup; its card does not say with which weights. Ours is a single pass on
2026-12-25, 7.5 hours on two cards with four tasks at a time and `MAXLEN=524288`. One task counts as unsolved because its checker
timed out. The run came before `keepmsg`, so the model did not see some of its own earlier status lines.

## Results

280 W per card. "Before" is the version published on 2026-12-20: its short turns, agent replays and five-agent run were
measured again with the same benches (`results/round3b/r2_*`), the other rows are the published numbers (`results/combined/c2`).
What changed is in [notes/round3.md](notes/round3.md).

| | 2 GPUs before | **2 GPUs, `launch/general.sh`** | 1 GPU before | **1 GPU, `launch/onegpu.sh`** |
|---|---|---|---|---|
| cold prompt 16K / 64K / 131K, time to first token (s) | 5.2 / 22.6 / 50.8 | **3.6 / 15.8 / 36.7** | 9.0 / 39.1 / - | **6.6 / 29.3 / -** |
| 16K cached + 512 / 1,000 / 3,000 new tokens (ms) | 234 / 429 / 1,076 | **165 / 273 / 683** | 307 / 593 / 1,733 | 308 / **480 / 1,313** |
| next turn after a 1,000-token answer, + 500 new tokens (ms) | 560 | **195** | | |
| agent replay, 1 agent: thinking / tool calls (tok/s) | 169 / 355 | **207 / 576** | 115 / 250 | **140 / 368** |
| agent replay, 3 agents, each: thinking / tool calls | 82 / 173 | **120 / 270** | 59 / 135 | **81 / 195** |
| standard agent turn, 1 / 3 agents (s) | 2.30 / 4.43 | **1.74 / 3.03** | 3.33 / 6.04 | **2.65 / 4.65** |
| 1 stream, prose / code, greedy (tok/s) | 144 / 269 | 150 / 307 | 103 / 191 | 99 / 204 |
| 1 stream, prose / code, temperature 0.7 | 134 / 258 | 145 / 274 | 100 / 203 | 104 / 191 |
| 4 streams together, prose / code, greedy | 312 / 540 | **486 / 706** | 251 / 420 | **310 / 490** |
| KV pool (tokens) / longest context | 1.48M / 262K | 1.37M / 262K | 266K / 196K | 353K / **262K** |

Stock vLLM on the same 2 GPUs and weights, 1 stream, prose / code, greedy: 68 / 68 tok/s without a drafter, 98 / 211 with
Meta's drafter at the 15 draft tokens Meta suggests ([REPORT.md section 3](REPORT.md#3-what-was-added-on-top-of-stock-each-measured-1-stream-decode_ab-greedy)).

- **general**: DFlash-2 with a draft length picked every step, 262K max context. `agent.sh` is now the same profile under its
  old name.
- **long1m**: general with 1,048,576 max context, 2 sequences and 2,048-token chunks (KV pool 1.67M tokens). A prompt of 1M tokens:
  846 s cold (971 before), the next turn starts after 0.78 s (1.60), decode 277 tok/s (196; 209 in another run with fewer accepted
  drafts). It uses `ATTN=fi_global`, which is
  faster beyond ~200K tokens; set it on `general` too if your sessions live there (KV pool 1.21M then).
- **onegpu**: one 3090 (GPU 0, port 8031), 262K max context, 4 sequences; the other card stays free. It refuses requests
  for logprobs, which frees ~1 GiB for the KV pool; `VLLM_EXTRA= MAXLEN=196608 launch/onegpu.sh` allows them.
- The replay (`bench/agent_replay.py`) runs multi-turn coding tasks with thinking and tool calls at Meta's default sampling
  (temperature 1), so it is the closest number to real use. A standard turn is the median wait plus 270 thinking and 145 tool-call
  tokens. Single-stream numbers move by 10-15% from run to run with how many drafts are accepted.
- The prose and code rows ask for 512 tokens at reasoning effort `low`; "temperature 0.7" also sets top_p 0.8, top_k 20 and a
  presence penalty of 1.5. Speeds with speculative decoding depend heavily on the prompt, so compare them with other recipes
  only on the same prompt and settings.
- On LocalMaxxing's two standard prompts (thinking on, temperature 1, 1,024 tokens, median of 7): 308 / 243 tok/s on two cards and
  205 / 167 on one (reasoning / code). Others are faster there, at 350 W with core and memory overclocks (as listed on
  2026-12-25): vLLM on two cards with NVLink 438 / 283; QEngine, another engine, 563 / 448 on two and 363 / 282 on one.

**Several agents at once** (`bench/multi_agent.py`, 2 GPUs): five agents start 3 s apart, each with a cold 64K repository
prompt, then 4 turns that each add an 8K-token tool result and get a 256-token answer.

| | before | **now** |
|---|---|---|
| follow-up turn (+8K tokens, 256 out), mean / longest | 27.3 / 92.9 s | **9.5 / 15.9 s** |
| decode per agent during follow-ups, slowest / median | 14 / 22 tok/s | **36 / 67 tok/s** |
| cold 64K start, first ... last agent | 23 ... 101 s | 16 ... 125 s |
| whole run | 191 s | 159 s |
| needles (3 per agent) | 3/3 each | 3/3 each |

Prefill is the shared limit: while one agent loads a long prompt, `prefillsched` lets the others decode 16 steps between two
chunks. That keeps everyone else working, and it is why the last cold start now waits longer.

Raw data: [`results/round3c`](results/round3c) (this version; the agent replays are in `replay3_2gpu` and `replay3_1gpu`), [`results/combined/c2`](results/combined/c2) and
[`results/multi64`](results/multi64) (round 2); index in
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
   launch/general.sh        # or launch/long1m.sh, launch/onegpu.sh
   docker logs -f muse-glimmer    # ready in ~70 s, the first boot takes a minute or two longer (muse-glimmer-1gpu for onegpu)
   ```
   The OpenAI-compatible API is on `http://127.0.0.1:8030/v1` (1 GPU: `:8031`), model name `muse-glimmer-1.5-30b`,
   tool and reasoning parsers `muse_glimmer`. Reasoning effort: `"chat_template_kwargs": {"reasoning_effort":
   "low|medium|high|xhigh"}` (default xhigh). Meta's sampling defaults: temperature 1.0, top_p 0.95, top_k 64. Stop with
   `launch/stop.sh` (`NAME=muse-glimmer-1gpu launch/stop.sh` for the 1-GPU server). Paths, ports and every other knob
   are switches in the `launch/serve.sh` header (`MODEL_DIR`, `DRAFT_DIR`, `PORT`, `GPUS`, `MAXLEN`, `OVERLAYS`, ...).

## Reproduce the numbers

```bash
PROFILE=general scripts/fullsuite.sh mylabel ""     # boots the profile, runs bench/run_suite.sh into results/mylabel
RDIR=results/mine tests/w4a8_ab.sh try1 general "MAXLEN=131072" "decode turn cold agents5"   # one boot, chosen benches; settings go in the third argument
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
| `hostar_ce` + `hostll` + `hostp7` | TP2 all-reduce without P2P: mapped host memory for decode (both directions packed into full PCIe packets), DMA copy engines for prefill sizes (from the Qwen4 recipe) | bit-exact vs NCCL |
| `pov` | prefill all-reduce overlap: steps of 129+ tokens run as 2 row parts, the first part's all-reduce hides behind the second part's compute | summation order |
| `had8` | INT8 prefill: Meta's INT4 codes and the activations are rotated by a 128-point Hadamard and multiplied with INT8 tensor cores, MLP layers only, no second weight copy ([notes/had8.md](notes/had8.md); idea from [issue 1](https://github.com/lulakien/muse-glimmer-1.5-30b-rtx3090/issues/1)) | KL vs BF16 +0.5% |
| `gqa_attn` | GQA-packed Triton paged attention for spec-verify and drafter queries and for short prefills (FlashAttention-2 re-reads the KV per query head there) | summation order |
| `tiles` | GEMM tile shapes measured on the 3090 for steps of up to 96 token rows, replacing humming's built-in choice: the largest decode GEMM takes 9-14% less time at 8-32 rows, the smaller ones 4-24% ([`patches/tiles`](patches/tiles)) | rounding error within 2.4% of humming's own tiles, mostly smaller |
| `mgfuse` | the q/k/v and output-gate projections as one GEMM | summation order |
| `draftopt` + `adaptk` | drafter trims, and a draft length of 3, 7, 11 or 15 picked every step from recent acceptance and a measured step-time table | the target verifies every token |
| `sampdraft` | at temperature > 0 the drafter samples its drafts and the target verifies them as a block: 25% more thinking tokens per step at Meta's default temperature | same output distribution as without drafts ([tests](notes/round3.md#thinking-text-at-temperature-1-sampled-drafts)) |
| `prefillsched` | several agents: shortest prefill first, 16 decode steps between two prefill chunks | scheduling only |
| `keepans` + `segtok` | the next turn reuses the previous answer's KV, idle agents stay cached longer, and a long chat is not tokenized again every turn | same tokens |
| `keepmsg` | returns two things vLLM's `muse_glimmer` parsers lose: the status line the model writes before a tool call, and string arguments that look like JSON (file content `{"a": 1}` arrived as an object) | text returned to the client only |

`launch/serve.sh` also removes the training-only `{% generation %}` lines from Meta's chat template: vLLM's boot check
fails on them, and then every inline system reminder of a `/v1/messages` client (Claude Code) empties the prefix cache.
What was measured, tried and rejected is in [REPORT.md](REPORT.md) and [`notes/`](notes/)
([round 3](notes/round3.md) is the latest).

## Roadmap / help wanted

| # | item | expected effect | status |
|---|---|---|---|
| 1 | DeepSWE again with `keepmsg`, several passes, and with BF16 or fp16 prefill for comparison | what the 4-point gap to Meta's score is | open |
| 2 | vision: images work with `TEXT_ONLY=0` (`tests/vision_check.py`); video and a benchmark such as OCRBench are not tested | image input | partly done |
| 3 | a drafter trained on agent transcripts: thinking text accepts 3.4 tokens per step, tool calls 9.0 | faster thinking | open |
| 4 | attention projections in INT8 with less error (o_proj has the largest) | up to 5% of prefill | open |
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
  flip greedy choices at exact near-ties (two candidate tokens within ~0.01 logprob). The same request can also differ a little
  from run to run once its prompt has about 1,000 new tokens or more; that also happens with the prefill overlays off, and INT8
  prefill makes it larger. It is small: KL about 0.0001 between two runs, the same most likely token in 234 of 234 repeated turns.
- **The Rust frontend is off** (`RUST_FE=0`): it has no `muse_glimmer` tool/reasoning profile.
- **Prefill is compute-bound** and slows with a lower power cap; cold 64K takes ~16 s on 2 GPUs. A cold 1M prompt takes 14 min
  (the next turns on the cached prefix start within a second).
- **NVLink is not used**: the all-reduces go through pinned host memory and the copy engines.
- **Images are off by default** (`TEXT_ONLY=0` turns them on). The image encoder needs GPU memory: on 2x 20 GB cards the KV pool went from
  842K to 406K tokens. Checked with synthetic pictures only (`tests/vision_check.py`); video is untested.
- **The first boot compiles kernels** (a minute or two, cached under `~/.cache/muse-glimmer`).
- **Measured tables are for this card**: `tiles` and the step times in `adaptk` come from 3090s at 280 W. On another GPU run
  `patches/tiles/run_sweep.sh`, then `scripts/adaptk_ab.sh calib` (2 GPUs; copy the table it writes to `patches/adaptk/`), or
  switch the tiles off with `EXTRA_ENV=-e,MUSE_TILES=0`.

## Layout

```
launch/      serve.sh (all switches in its header), general.sh, agent.sh, long1m.sh, onegpu.sh, stop.sh, image.env
patches/     the overlays (README.md lists them); each has mounts.txt, most an env file, stock.sha256/stock.diff where it replaces a file
quant/       convert_humming.py (Meta INT4 -> humming W4A16, lossless), make_lmhead4.py (INT4 lm_head/embedding variant)
bench/       stdlib benchmark harness (README.md lists the scripts), kl_ref.py (KL vs the BF16 reference)
scripts/     fetch.sh, fullsuite.sh, combined.sh (same-window A/B), bisect_al.sh, test_1m.sh, profiling, quality/
tests/       conversion checks (nibble order, bit-exact codes), layer benchmarks, W4A8 kernel tests
results/     raw JSON per configuration (README.md is the index); profile/ has trace summaries
notes/       engineering notes per topic (decisions, pov, attention, drafter, comms, fusions, quality, w4a8, had8, round3)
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
