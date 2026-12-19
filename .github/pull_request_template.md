## What and why

<!-- One or two sentences. Link the issue if there is one. -->

## Measurements (A/B, same machine, same image)

| | before | after |
|---|---|---|
| decode step ms at 16K context (tok/s divided by acceptance length), general / onegpu | | |
| decode tok/s prose / code (c1 greedy, `bench/decode_ab.py`) | | |
| cold TTFT 16K / 64K (s) | | |
| KV pool (tokens) | | |

Hardware, profile and power limit:

## Quality gate

- [ ] greedy outputs (`bench/greedy_ref.py compare`, and `bench/greedy_long.py` for decode/attention changes) identical, or every divergence at an exact near-tie
- [ ] NLL (`bench/nll.py`) 0.9407-0.9410; prompt logprobs (`bench/logprob_ref.py compare`) unchanged
- [ ] tool-call parity (`bench/toolcall_parity.py`) PASS
- [ ] needles 3/3 at 16K/64K (and 128K if prefill or attention changed)
- [ ] numerics change (not just summation order): KL vs the BF16 reference (`bench/kl_ref.py`, notes/quality.md) no worse than the default
- [ ] kernel change: a standalone test against the stock kernel or an fp32/fp64 reference, in the overlay folder

## Housekeeping

- [ ] new behaviour sits behind an overlay or env switch, documented in `patches/README.md` (and `launch/serve.sh` if it is a launcher switch)
- [ ] the overlay's `stock.sha256` and `stock.diff` are current
- [ ] README / REPORT.md updated if numbers or behaviour changed
