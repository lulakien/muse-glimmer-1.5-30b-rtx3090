#!/usr/bin/env bash
# KL vs Meta's BF16 in ONE GPU hold: (1) BF16 reference (retries with more layers offloaded if the first boot dies;
# keeps the full server log), (2) KL of the current default and of default + w4a8 (TP2, --enable-scale-out).
# usage: nice flock /tmp/qwen4-gpu.lock scripts/kl_hold.sh TAG
set -u; cd "$(dirname "$0")/.."
source scripts/quality/lib.sh
tag=${1:-k1}; R=results/quality; mkdir -p "$R"
DEF=${DEF:-hostar_ce,hostll,lmhead4,embed4,pov,gqa_attn,draftopt}
if [ ! -f data/quality/ref_bf16.npz ]; then
  for off in ${OFFS:-3,1 2,1}; do
    echo "=== BF16 reference OFF=$off $(date +%T)"; q_mem
    docker rm -f muse-glimmer >/dev/null 2>&1
    OFF=$off MNBT=${MNBT_REF:-4096} FORCE=1 scripts/quality/serve_bf16_ref.sh > "$R/bf16_launch_$off.txt" 2>&1
    ( while sleep 20; do q_mem; done ) > "$R/bf16_mem_$off.log" 2>&1 & MON=$!
    if q_wait 8030 muse-glimmer 360 > "$R/bf16_wait_$off.log" 2>&1; then
      docker logs muse-glimmer 2>&1 | grep -iE "offload|Model loading took|KV cache size" | tail -5 | sed 's/^/  /'
      nice python3 -B bench/kl_ref.py record --k 64 --out data/quality/ref_bf16.npz \
        --note "Meta BF16 rev 4bc2b40, bf16 act, fp32 lm_head out, TP2 prefetch offload OFF=$off" > "$R/bf16_record.log" 2>&1
      echo "  record rc=$? $(tail -1 "$R/bf16_record.log")"
      docker logs muse-glimmer > "$R/bf16_server_$off.log" 2>&1; kill $MON; q_mem
      docker rm -f muse-glimmer >/dev/null 2>&1
      break
    fi
    kill $MON
    docker logs muse-glimmer > "$R/bf16_server_$off.log" 2>&1 || true
    echo "  boot failed; root cause candidates:"
    grep -nE "Error|error|memory|CUDA out" "$R/bf16_server_$off.log" | grep -v "^\s*$" | head -8 | cut -c1-240 | sed 's/^/  | /'
    docker rm -f muse-glimmer >/dev/null 2>&1
  done
fi
[ -f data/quality/ref_bf16.npz ] || { echo "no BF16 reference; stopping"; exit 1; }
tests/w4a8_ab.sh "${tag}_base" general "VLLM_EXTRA=--enable-scale-out MAXLEN=300000 OVERLAYS=$DEF" "kl"
tests/w4a8_ab.sh "${tag}_w4a8" general "VLLM_EXTRA=--enable-scale-out MAXLEN=300000 OVERLAYS=$DEF,w4a8" "kl stats"
python3 bench/kl_ref.py report "$R/w4a8_${tag}_base.npz" "$R/w4a8_${tag}_w4a8.npz" --base "w4a8_${tag}_base" \
  --md "$R/w4a8_${tag}.md" > "results/w4a8/${tag}_kl_report.txt" 2>&1
tail -30 "results/w4a8/${tag}_kl_report.txt"
echo "KL_HOLD_DONE $(date +%T)"
