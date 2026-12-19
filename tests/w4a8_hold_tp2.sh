#!/usr/bin/env bash
# ONE GPU hold (caller: flock /tmp/qwen4-gpu.lock tests/w4a8_hold_tp2.sh TAG): TP2 baseline (launch/general.sh
# defaults) then the same + the w4a8 overlay, same window. Both with --enable-scale-out (routes only) for the KL harness.
set -u; cd "$(dirname "$0")/.."
tag=${1:-tp2}
grep -q "variant check: PASS" results/w4a8/run3.log || { echo "variant check has not passed; not running"; exit 3; }
trap 'docker rm -f muse-glimmer >/dev/null 2>&1' EXIT
KL=kl; [ -f data/quality/ref_bf16.npz ] || { KL=; echo "no data/quality/ref_bf16.npz yet: skipping kl"; }
DEF=hostar_ce,hostll,lmhead4,embed4,pov
tests/w4a8_ab.sh "${tag}_base" general "VLLM_EXTRA=--enable-scale-out OVERLAYS=$DEF" "ttft decode greedyrec $KL stats"
export GREF=results/w4a8/${tag}_base/greedy.json
tests/w4a8_ab.sh "${tag}_w4a8" general "VLLM_EXTRA=--enable-scale-out OVERLAYS=$DEF,w4a8" \
  "ttft decode greedycmp $KL needle nll lp tool stats"
[ -n "$KL" ] && python3 tests/w4a8_kl_cov.py "results/quality/w4a8_${tag}_base.npz" "results/quality/w4a8_${tag}_w4a8.npz" \
  > "results/w4a8/${tag}_kl_cov.txt" 2>&1 && cat "results/w4a8/${tag}_kl_cov.txt"
echo "hold done $(date +%T)"
