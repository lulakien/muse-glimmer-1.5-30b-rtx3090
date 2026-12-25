#!/usr/bin/env bash
# One-shot combined test: baseline vs "all candidate overlays together", TP2 and 1 GPU, same window.
# usage: nice flock /tmp/qwen4-gpu.lock scripts/combined.sh RUN "TP2_EXTRA_OVERLAYS" "1GPU_EXTRA_OVERLAYS" [TP2_EXTRA_ENV]
#   e.g. scripts/combined.sh c1 gqa_attn,fi_nosync,draftopt gqa_attn,fi_nosync,draftopt
# Per config: greedy_ref (record for base / compare vs base), decode_ab, agent_stream (cold TTFT + warm decode);
# candidates also get NLL, toolcall_parity, needles, prompt-logprob compare vs the bf16 reference.
# BASE2 / BASE1 / XENV1 (environment) override the baseline overlay sets and add 1-GPU candidate env.
# Skips a phase with SKIP_TP2=1 / SKIP_1GPU=1 / SKIP_BASE=1 (reuses results/combined/<RUN>/*_base).
set -u
cd "$(dirname "$0")/.."
RUN=$1; X2=$2; X1=$3; XENV=${4:-}
OUT=results/combined/$RUN; mkdir -p "$OUT"
BASE2=${BASE2:-hostar_ce,hostll,lmhead4,embed4,pov}
BASE1=${BASE1:-lmhead4,embed4}
XENV1=${XENV1:-}  # like TP2_EXTRA_ENV, for the 1-GPU candidate
LP_BF16=results/ab_dtype/lp_bf16.json

stop_all() { NAME=muse-glimmer launch/stop.sh >/dev/null 2>&1; NAME=muse-glimmer-1gpu launch/stop.sh >/dev/null 2>&1; }

# boot LABEL PROFILE PORT NAME OVERLAYS
boot() {
  local R=$OUT/$1 prof=$2 port=$3 name=$4 ov=$5
  mkdir -p "$R"; stop_all
  echo "=== $1 ($prof OVERLAYS=$ov) $(date +%T)"
  local ml=196608 xe=""; [ "$prof" = general ] && { ml=300000; xe=$XENV; }
  [ "$1" = g1_cand ] && xe=$XENV1
  env FORCE=1 MAXLEN=$ml OVERLAYS="$ov" EXTRA_ENV="$xe" launch/$prof.sh > "$R/launch.txt" 2>&1
  for i in $(seq 1 180); do
    sleep 5
    curl -sf "localhost:$port/v1/models" >/dev/null && break
    docker ps -q -f "name=^${name}\$" | grep -q . || { echo "  BOOT FAILED"; docker logs "$name" > "$R/server.log" 2>&1; tail -30 "$R/server.log" | sed 's/^/  | /'; return 1; }
  done
  curl -sf "localhost:$port/v1/models" >/dev/null || { echo "  BOOT TIMEOUT"; docker logs "$name" > "$R/server.log" 2>&1; return 1; }
  cp "logs/$name.last_cmd.txt" "$R/command.txt" 2>/dev/null
  echo "  booted $(date +%T)"
  docker logs "$name" 2>&1 | grep -oE "GPU KV cache size: [0-9,]+ tokens|Model loading took [0-9.]+ GiB" | sort -u | sed 's/^/  /'
  docker logs "$name" 2>&1 | grep -E "\[gqa_attn\]|\[fi_nosync\]|\[draftopt\]|\[lgreedy\]|\[hostpf\]|\[pov\] prefill overlap|\[had8\] Hada" | sed 's/^.*\] \[/[/' | sort | uniq -c | head -12 | sed 's/^/  /'
}

# measure LABEL PORT NAME CONTEXTS KIND(base|cand) BASEREF NEEDLES
measure() {
  local R=$OUT/$1 port=$2 name=$3 ctx=$4 kind=$5 ref=$6 needles=$7
  export BASE=http://127.0.0.1:$port
  if [ "$kind" = base ]; then
    nice python3 bench/greedy_ref.py record --n 256 --out "$R/greedy.json" > "$R/greedy.log" 2>&1; tail -1 "$R/greedy.log" | sed 's/^/  greedy: /'
    nice python3 bench/greedy_long.py record --contexts 4096,16384 --out "$R/greedy_long.json" > "$R/greedy_long.log" 2>&1; tail -2 "$R/greedy_long.log" | sed 's/^/  greedy_long: /'
  else
    nice python3 bench/greedy_ref.py compare --ref "$ref" --n 256 --out "$R/greedy_cmp.json" > "$R/greedy.log" 2>&1; tail -3 "$R/greedy.log" | sed 's/^/  greedy: /'
    nice python3 bench/greedy_long.py compare --contexts 4096,16384 --ref "${ref%/greedy.json}/greedy_long.json" --out "$R/greedy_long_cmp.json" > "$R/greedy_long.log" 2>&1; tail -2 "$R/greedy_long.log" | sed 's/^/  greedy_long: /'
  fi
  nice python3 bench/decode_ab.py --label "$1" --tokens 512 --reps 3 --c4-reps 1 --warmup 1 --out "$R/decode_ab.json" > "$R/decode_ab.log" 2>&1
  tail -8 "$R/decode_ab.log" | sed 's/^/  decode: /'
  nice python3 bench/agent_stream.py --contexts "$ctx" --max-tokens 256 --reps 0 --warmup 1 --label "$1" --out "$R/agent_stream.json" > "$R/agent_stream.log" 2>&1
  tail -12 "$R/agent_stream.log" | sed 's/^/  agent: /'
  if [ "$kind" = cand ]; then
    nice python3 bench/logprob_ref.py compare --ref "$LP_BF16" --out "$R/lp_vs_bf16.json" > "$R/lp.log" 2>&1; tail -2 "$R/lp.log" | sed 's/^/  lp: /'
    nice python3 bench/nll.py --out "$R/nll.json" > "$R/nll.log" 2>&1; tail -2 "$R/nll.log" | sed 's/^/  nll: /'
    nice python3 bench/toolcall_parity.py --out "$R/toolcall.json" > "$R/toolcall.log" 2>&1; tail -2 "$R/toolcall.log" | sed 's/^/  tool: /'
    nice python3 bench/needle.py --lengths "$needles" --max-tokens 1024 --out "$R/needle.json" > "$R/needle.log" 2>&1; grep -iE "recall|found|pass" "$R/needle.log" | tail -4 | sed 's/^/  needle: /'
  fi
  docker logs "$name" > "$R/server.log" 2>&1
  grep -ciE "Traceback|CUDA error|illegal memory" "$R/server.log" | sed 's/^/  server-log error-ish lines: /'
}

if [ "${SKIP_TP2:-0}" != 1 ]; then
  if [ "${SKIP_BASE:-0}" != 1 ]; then
    boot tp2_base general 8030 muse-glimmer "$BASE2" && measure tp2_base 8030 muse-glimmer short,16k,64k,131k base - -
  fi
  boot tp2_cand general 8030 muse-glimmer "$BASE2,$X2" && \
    measure tp2_cand 8030 muse-glimmer short,16k,64k,131k cand "$OUT/tp2_base/greedy.json" 16000,64000,128000
fi
if [ "${SKIP_1GPU:-0}" != 1 ]; then
  if [ "${SKIP_BASE:-0}" != 1 ]; then
    boot g1_base onegpu 8031 muse-glimmer-1gpu "$BASE1" && measure g1_base 8031 muse-glimmer-1gpu short,16k,64k base - -
  fi
  boot g1_cand onegpu 8031 muse-glimmer-1gpu "$BASE1,$X1" && \
    measure g1_cand 8031 muse-glimmer-1gpu short,16k,64k cand "$OUT/g1_base/greedy.json" 16000,64000
fi
stop_all
echo "ALL_DONE $(date +%T)"
