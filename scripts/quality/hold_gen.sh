#!/usr/bin/env bash
# GPU hold 1: default TP2 server (launch/general.sh + --enable-scale-out) generates the model-written part of the
# corpus, tokenizes the whole corpus, and self-checks the token-id scoring path. Run inside flock.
cd "$(dirname "$0")/../.."
source scripts/quality/lib.sh
trap 'docker rm -f muse-glimmer >/dev/null 2>&1' EXIT
q_mem
env VLLM_EXTRA=--enable-scale-out FORCE=1 launch/general.sh || exit 1
q_wait 8030 muse-glimmer || exit 1
q_mem
python3 -B scripts/quality/apicheck.py || exit 1
nice python3 -B scripts/quality/build_corpus.py chat --ae-minutes "${AE_MINUTES:-18}" || exit 1
nice python3 -B scripts/quality/build_corpus.py tokenize || exit 1
q_mem
# self-check: the default config recorded as a top-20 reference, then compared with itself (expect KL = 0)
nice python3 -B bench/kl_ref.py record --k 20 --out results/quality/selfref_general_dflash.npz --quiet \
  --note "launch/general.sh (DFlash-2 k=7) + --enable-scale-out" || exit 1
nice python3 -B bench/kl_ref.py compare --ref results/quality/selfref_general_dflash.npz --label selfcheck_general_dflash \
  --limit-docs 12 --quiet
q_mem
