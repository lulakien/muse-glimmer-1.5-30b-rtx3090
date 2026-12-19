#!/usr/bin/env bash
# DFlash-2 drafter A/B (draftopt): one TP2 boot per config =
#   scripts/spec_sweep.sh 7 (1-stream decode_ab: tok/s, AL, step ms)
#   + bench/spec_al_bench.py (greedy, no thinking, concurrency 1: pooled AL + per-position acceptance on
#     MT-Bench / HumanEval / GSM8K / MBPP; drafter-only changes keep the target's greedy text, so this is paired)
#   + bench/greedy_ref.py compare vs REF (if REF is set; RECORD=1 records REF instead)
#   + optional bench/agent_stream.py (AGENT=1)
# then removes the container. Take the GPU lock around it:  flock /tmp/qwen4-gpu.lock scripts/draft_ab.sh ...
# usage: scripts/draft_ab.sh SUFFIX "EXTRA_ENV list (comma sep, e.g. -e,MUSE_DRAFT_CTXKV=1)" [extra serve env]
set -u
cd "$(dirname "$0")/.."
suf=$1; xenv=${2:-}; more=${3:-}
BASEENV="OVERLAYS=${DRAFT_OVERLAYS:-hostar_ce,hostll,lmhead4,embed4,pov,draftopt} MODEL_DIR=$HOME/data/models/muse-glimmer-1.5-30b-w4a16-lmh4-emb4 ATTN=fi_global"
[ -n "$xenv" ] && BASEENV="$BASEENV EXTRA_ENV=$xenv"
mkdir -p results/drafter
scripts/spec_sweep.sh 7 "$BASEENV $more" "_$suf" | tee "results/drafter/sweep_$suf.txt"
if curl -sf localhost:8030/v1/models >/dev/null; then
  python3 bench/spec_al_bench.py --sets ${AL_SETS:-mtbench,humaneval,gsm8k,mbpp} --n ${AL_N:-16} --concurrency 1 \
    --max-tokens ${AL_MAXTOK:-384} --no-thinking --out "results/drafter/al_$suf.json" 2>&1 | tee "results/drafter/al_$suf.txt"
  if [ "${RECORD:-0}" = 1 ]; then
    python3 bench/greedy_ref.py record --out "results/drafter/greedy_$suf.json" > "results/drafter/greedy_$suf.txt" 2>&1
  elif [ -n "${REF:-}" ]; then
    python3 bench/greedy_ref.py compare --ref "$REF" --out "results/drafter/greedy_cmp_$suf.json" 2>&1 | tail -12 | tee "results/drafter/greedy_cmp_$suf.txt"
  fi
  if [ "${AGENT:-0}" = 1 ]; then
    python3 bench/agent_stream.py --contexts ${AGENT_CTX:-short,16k,64k} --reps 1 --warmup 1 --max-tokens 256 \
      --out "results/drafter/agent_$suf.json" > "results/drafter/agent_$suf.txt" 2>&1
    tail -30 "results/drafter/agent_$suf.txt"
  fi
  docker logs muse-glimmer 2>&1 | grep -E "draftopt|KV cache|kv_cache|GiB|Error|error" | grep -v "INFO.*metrics" | tail -30 > "results/drafter/log_$suf.txt"
fi
docker rm -f muse-glimmer >/dev/null 2>&1 || true
