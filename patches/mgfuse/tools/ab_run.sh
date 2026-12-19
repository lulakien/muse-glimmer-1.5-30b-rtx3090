#!/usr/bin/env bash
# mgfuse A/B driver (run INSIDE one `flock /tmp/qwen4-gpu.lock`): for each "LABEL|ENV..." argument, boot TP2 via
# scripts/spec_sweep.sh (k=7 decode_ab -> step ms), then greedy_ref (first config records, later ones compare
# against it); logprob_ref/nll for labels matching QUALITY_RE (all with QUALITY=1); needles 16K/64K +
# toolcall_parity for labels matching GATES_RE. Leaves no container running.
#   patches/mgfuse/tools/ab_run.sh "base|OVERLAYS=hostar_ce,hostll,lmhead4,embed4" "norm|OVERLAYS=...,mgfuse EXTRA_ENV=-e,MUSE_FUSE_NORM=1"
set -u
cd "$(dirname "$0")/../../.."
OUT=results/mgfuse; mkdir -p "$OUT"
COMMON="MODEL_DIR=$HOME/data/models/muse-glimmer-1.5-30b-w4a16-lmh4-emb4 ATTN=fi_global"
REF=""
for spec in "$@"; do
  label=${spec%%|*}; envs=${spec#*|}
  echo "=== $label: $envs  ($(date +%T))"
  scripts/spec_sweep.sh 7 "$COMMON $envs" "_mg_$label" 2>&1 | tee "$OUT/${label}_sweep.txt"
  if ! curl -sf localhost:8030/v1/models >/dev/null; then echo "$label: server not up"; docker logs muse-glimmer 2>&1 | tail -40 > "$OUT/${label}_bootfail.log"; continue; fi
  docker logs muse-glimmer 2>&1 | grep -i "mgfuse\|cache dir\|torch.compile\|Compil\|error" | tail -20 > "$OUT/${label}_boot.log"
  if [ -z "$REF" ]; then
    REF="$OUT/${label}_greedy.json"
    python3 bench/greedy_ref.py record --out "$REF" 2>&1 | tail -2
  else
    python3 bench/greedy_ref.py compare --ref "$REF" --out "$OUT/${label}_greedy_cmp.json" 2>&1 | tail -2
  fi
  if [ "${QUALITY:-0}" = 1 ] || [[ $label =~ ${QUALITY_RE:-^$} ]]; then
    python3 bench/logprob_ref.py compare --ref results/ab_dtype/lp_bf16.json --out "$OUT/${label}_lp.json" 2>&1 | tail -3
    python3 bench/nll.py --out "$OUT/${label}_nll.json" 2>&1 | tail -2
  fi
  if [[ $label =~ ${GATES_RE:-^$} ]]; then
    python3 bench/needle.py --lengths 16000,64000 --out "$OUT/${label}_needle.json" 2>&1 | tail -3
    python3 bench/toolcall_parity.py --out "$OUT/${label}_toolcall.json" 2>&1 | tail -3
  fi
done
docker rm -f muse-glimmer >/dev/null 2>&1 || true
echo "=== done $(date +%T)"
