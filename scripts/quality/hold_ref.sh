#!/usr/bin/env bash
# GPU hold 2 (one-time): boot Meta's BF16 checkpoint (scripts/quality/serve_bf16_ref.sh) and dump the top-64 prompt
# logprobs of the whole corpus -> data/quality/ref_bf16.npz. Run inside flock.
cd "$(dirname "$0")/../.."
source scripts/quality/lib.sh
trap 'docker rm -f muse-glimmer >/dev/null 2>&1' EXIT
q_mem
FORCE=1 scripts/quality/serve_bf16_ref.sh || exit 1
( while sleep 30; do q_mem; done ) & MON=$!
q_wait 8030 muse-glimmer 300 || { kill $MON; exit 1; }
docker logs muse-glimmer 2>&1 | grep -iE "offload|PrefetchOffloader|head dtype|Loading weights took|Model loading took|KV cache|Available KV" | tail -12
nice python3 -B bench/kl_ref.py record --k 64 --out "${REF_OUT:-data/quality/ref_bf16.npz}" \
  --note "Meta BF16 rev 4bc2b40, bf16 act, fp32 lm_head out, TP2 prefetch offload $(grep -o 'offload-group-size [0-9]*' logs/muse-glimmer.last_cmd.txt)"
rc=$?
kill $MON
q_mem
exit $rc
