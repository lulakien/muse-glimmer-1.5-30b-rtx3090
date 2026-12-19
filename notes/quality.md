# Quality harness: teacher-forced KL vs Meta's BF16 model

Built 2026-12-19 by the quality agent. Tool: `bench/kl_ref.py`. Corpus + reference: `data/quality/`
(provenance: `data/quality/MANIFEST.md`). Results: `results/quality/*.npz`, tables `results/quality/*.md`.

## How to use it (other agents)

1. Start the server you want to judge **with the scale-out endpoints** (adds routes only, no numerics change):
   `VLLM_EXTRA=--enable-scale-out <your env> launch/general.sh` (append to an existing VLLM_EXTRA with a comma).
   SPEC=none is fine and boots faster (prompt logprobs do not depend on the drafter — see "checks" below).
2. Inside your GPU hold, score the default and your candidate in the same window:
   ```bash
   python3 bench/kl_ref.py compare --label mychange_default          # server = current default config
   python3 bench/kl_ref.py compare --label mychange_candidate        # server = default + your switch
   python3 bench/kl_ref.py report results/quality/mychange_default.npz results/quality/mychange_candidate.npz \
       --base mychange_default --md results/quality/mychange.md
   ```
   `BASE=http://127.0.0.1:8031` (or `--base-url`) for the 1-GPU server. One `compare` takes ~2-3 min on TP2 (294K tokens, one document at a time).
3. Apply the acceptance rule below to the `ΔKL vs base` column.

## Acceptance rule

A change that alters numerics beyond summation order is adopted only if the paired `ΔKL vs base` over `all` is <= 0
within its 95% CI, and no slice (`code`, `tool`, `gen`) gets clearly worse (CI entirely above 0). Summation-order-only
changes are judged by greedy identity and NLL instead (`bench/greedy_ref.py`, `bench/nll.py`).

## What is measured

- **Corpus** (`data/quality/corpus.jsonl`, frozen token ids): 125 documents, 293,824 scored tokens (code 98,942 / tool 134,381 / prose 60,501). Slices: `code` (source files, git
  diffs, code Q&A), `tool` (multi-turn agentic coding transcripts with tool calls and real tool results; function
  calling), `prose` (wikitext, multilingual Wikipedia, GSM8K, chat answers). Group `gen` = rows predicting tokens
  the model generates itself in conversations (reasoning, replies, tool calls), across all slices.
- **Reference** (`data/quality/ref_bf16.npz`): Meta's BF16 checkpoint (rev 4bc2b40) served by the same pinned image
  on TP2 (`scripts/quality/serve_bf16_ref.sh`): bf16 weights and activations, lm_head GEMM with fp32 output
  (`--hf-overrides {"head_dtype":"float32"}`: the stock bf16 logits are rounded to bf16, ~0.06-0.12 logit units at
  |logit| 16-20 after the softcap, which would add a noise floor to every comparison), no drafter, no overlays.
  51.9 GiB of language-model weights do not fit 2 x 24 GB, so vLLM's prefetch offloader keeps 17 of 52 decoder
  layers (every 3rd) in pinned host RAM and copies each to the GPU just before it runs: exact, only slower.
  Stored: top-64 token ids + logprobs and the actual next token's logprob for every row.
- **Served side**: `compare` sends each document's token ids to `/inference/v1/generate` with
  `prompt_logprob_token_ids` = the reference's top-K ids for every row (K=20, the server's default
  `--max-logprobs`) and `prompt_logprobs=1` (actual token + served argmax). Documents are sent one at a time
  (fixed batch composition), prefix cache is bypassed for these requests.
- **KL estimator** (per row): support S = reference top-K ∪ {actual next token};
  KL = Σ_{i∈S} p_i (log p_i − log q_i) + p_tail log(p_tail / q_tail) with p_tail = 1 − Σ_S p, q_tail = 1 − Σ_S q.
  This is the exact KL of P and Q coarsened to "each token of S + one tail bucket": ≥ 0, a lower bound on the
  full-vocabulary KL, and the partition depends only on the reference, so every config is measured on identical
  terms. The reference keeps 95.9% of its probability mass inside S on average (code 98.0%, tool 93.7%, prose 97.2%).
- **Other columns**: mean |Δ logprob| of the actual next token, top-1 agreement (served argmax == BF16 argmax), NLL
  of the actual next token under the served model and under BF16.
- **CIs**: 95% cluster bootstrap over documents (2000 resamples, fixed seed 0, so a report is reproducible);
  `Δ vs base` is paired (same resampled documents for both configs), which cancels the document-to-document spread.

## Results

2026-12-19, TP2, same window (`results/w4a8/k1_kl_report.txt`; reference built with 26 of 52 layers offloaded,
`OFF=2,1`: `OFF=3,1` left only 2 GiB of KV and failed to start). KL x1e3 [95% CI]:

| slice | default (W4A16 fp16 + profile overlays) | + `w4a8` | ΔKL (paired) | top-1 agree default / w4a8 |
|---|---|---|---|---|
| all | 195.9 [146.9, 240.3] | 208.2 | +12.3 [10.3, 14.1] | 87.4% / 86.7% |
| code | 51.1 | 61.1 | +10.0 [8.6, 11.5] | 93.6% / 92.8% |
| tool | 365.9 | 382.2 | +16.3 [12.9, 19.1] | 80.8% / 80.0% |
| prose | 55.1 | 62.1 | +7.0 [4.7, 9.1] | 92.0% / 91.4% |
| gen (model-generated rows) | 33.4 | 40.5 | +7.1 [5.5, 8.4] | 94.6% / 94.0% |

Default by BF16 confidence: top-1 p >= 0.9 (56% of rows) 98.7% agreement; 0.7-0.9 91.9%; 0.5-0.7 81.3%; < 0.5 56.7%.
On public sources the served model's NLL is 0.9-5% (perplexity) above BF16 (llama.cpp 0.625 -> 0.634, vLLM source
0.838 -> 0.869, wikitext 1.823 -> 1.852); on Muse-generated sources it is below BF16 because it generated them.
W4A8 fails the acceptance rule (every slice worse).

## A/A floor

Not measured yet (would need two reference dumps or two boots of the same served config; `results/quality/selfcheck_*`
was a same-server self-consistency check of the harness only).

## Checks

`scripts/quality/apicheck.py` (fail-fast server checks); `kl_ref.py` verifies the corpus ids hash against the
reference; prompt logprobs do not depend on the drafter (spec decode only affects generated tokens).

## Files

- `bench/kl_ref.py` — record / compare / report.
- `scripts/quality/build_corpus.py` — corpus (static / chat / tokenize); `scripts/quality/apicheck.py` — fail-fast
  server checks; `scripts/quality/serve_bf16_ref.sh` — BF16 reference server; `scripts/quality/hold_gen.sh`,
  `hold_ref.sh`, `hold_matrix.sh` — the GPU holds used here (each one flock invocation).
- `data/quality/` — corpus, MANIFEST, reference; `results/quality/` — per-config row metrics (`.npz`) and tables.
