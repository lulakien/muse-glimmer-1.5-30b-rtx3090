# Contributing

Help is welcome: benchmark reports from other cards, bug reports, optimization ideas, and patches.
Open problems are listed in the README's [Roadmap](README.md#roadmap--help-wanted).

## The cheapest useful contribution: numbers from your machine

Start a profile (`onegpu.sh` with `VLLM_EXTRA= MAXLEN=196608`, because some benches read logprobs), run `bash bench/run_suite.sh mylabel` (or only `bench/decode_ab.py` and `bench/agent_stream.py`),
and open a **Benchmark report** issue with the output of `bash tools/env_report.sh`. Other GPUs (3090 Ti, A5000,
A6000, 4090), NVLink pairs, stock cards without gpu-unlock, other power limits and the 1-GPU profile on other cards
are all missing today.

## How the repo is put together

- `launch/serve.sh` mounts the files of each overlay in `patches/` read-only over the pinned image
  (`launch/image.env`). Overlays replace **whole files** or hook classes through a `.pth` import hook, so they only
  fit that exact image build. `patches/README.md` lists them.
- Every behaviour change sits behind an overlay or an environment switch (the overlay's `env` file, or the
  `launch/serve.sh` header).
- Overlays that replace a file keep `stock.sha256` (the image file they replace) and `stock.diff` (their change).
- `bench/` has everything the README numbers come from; `results/` holds the raw JSON (`results/README.md`).
- `REPORT.md` is the long write-up; `notes/` has the per-topic engineering notes.

## Ground rules for patches

1. **Quality first.** Meta's INT4 codes are served as trained (`quant/`). A change that alters numerics beyond
   summation order (activation quantization, KV quantization, logits shortcuts) must be opt-in. It becomes
   a default only with a KL measurement (`bench/kl_ref.py`) that shows no cost, or a small one that the README states
   next to the gain (INT8 prefill: +0.4% KL for 21% less prefill time).
2. **Measure A/B on the same machine and image**, back-to-back boots. `scripts/combined.sh` runs baseline and candidate
   in one window with the quality gates; judge decode by step time (tok/s divided by acceptance length), which does
   not move with speculative acceptance. Single-stream DFlash-2 tok/s moves ±10-15% between runs.
3. **Quality gate** (the PR template has the checklist): greedy outputs identical or diverging only at exact
   near-ties, NLL 0.940-0.941, tool-call parity PASS, needles 3/3. Drafter-only changes cannot change target
   outputs; judge them on acceptance length and step time.
4. **New switches default to the old behaviour** until they pass the gate on the profiles they touch.
5. Keep changes small and in the style of the file they touch. One PR per idea.

## Practical notes

- One server per GPU set: `launch/serve.sh` refuses to start a second server on the same image.
- Serialize GPU work with `flock /tmp/qwen4-gpu.lock` (shared with the sibling Qwen4 recipe). `scripts/fullsuite.sh`
  takes the lock itself, so do not wrap it in another `flock`.
- Delete `~/.cache/muse-glimmer/triton` after changing a Triton kernel if you see stale behaviour.

## License

By contributing you agree your contribution is licensed under Apache-2.0, like the rest of the repo.
