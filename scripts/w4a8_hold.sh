#!/usr/bin/env bash
# W4A8 (INT8-activation prefill) evaluation in ONE GPU hold:
#   1. BF16 reference for the KL harness (once; scripts/quality/hold_ref.sh -> data/quality/ref_bf16.npz)
#   2. TP2 default vs default + w4a8, same window: cold TTFT, greedy (decode must be untouched), KL vs BF16,
#      then needles / NLL / prompt logprobs / tool calls on the w4a8 config
#   3. (optional, G1=1) 1 GPU: default + pov(splits 1) + w4a8 -- the eager path w4a8 needs at TP1
# usage: nice flock /tmp/qwen4-gpu.lock scripts/w4a8_hold.sh TAG
set -u; cd "$(dirname "$0")/.."
tag=${1:-r1}
DEF=${DEF:-hostar_ce,hostll,lmhead4,embed4,pov,gqa_attn,draftopt}
DEF1=${DEF1:-lmhead4,embed4,gqa_attn,draftopt}
if [ ! -f data/quality/ref_bf16.npz ] && [ "${NOKL:-0}" != 1 ]; then
  echo "=== BF16 reference $(date +%T)"
  bash scripts/quality/hold_ref.sh > results/quality/hold_ref.log 2>&1; echo "  rc=$? $(tail -2 results/quality/hold_ref.log | tr '\n' ' ')"
  docker rm -f muse-glimmer >/dev/null 2>&1
fi
KL=kl; { [ -f data/quality/ref_bf16.npz ] && [ "${NOKL:-0}" != 1 ]; } || { KL=; echo "skipping kl (no BF16 reference or NOKL=1)"; }
tests/w4a8_ab.sh "${tag}_base" general "VLLM_EXTRA=--enable-scale-out MAXLEN=300000 OVERLAYS=$DEF" "ttft2 greedyrec $KL"
export GREF=results/w4a8/${tag}_base/greedy.json
tests/w4a8_ab.sh "${tag}_w4a8" general "VLLM_EXTRA=--enable-scale-out MAXLEN=300000 OVERLAYS=$DEF,w4a8" \
  "ttft2 greedycmp $KL needle nll lp tool stats"
if [ -n "$KL" ]; then
  python3 bench/kl_ref.py report "results/quality/w4a8_${tag}_base.npz" "results/quality/w4a8_${tag}_w4a8.npz" \
    --base "w4a8_${tag}_base" --md "results/quality/w4a8_${tag}.md" > "results/w4a8/${tag}_kl_report.txt" 2>&1
  cat "results/w4a8/${tag}_kl_report.txt" | tail -30
fi
if [ "${G1:-1}" = 1 ]; then
  tests/w4a8_ab.sh "${tag}_g1_w4a8" onegpu "OVERLAYS=$DEF1,pov,w4a8 EXTRA_ENV=-e,MUSE_POV_SPLITS=1" \
    "ttft2 needle16 nll lp tool stats"
fi
echo "W4A8_HOLD_DONE $(date +%T)"
