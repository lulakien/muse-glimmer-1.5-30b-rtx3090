#!/usr/bin/env bash
# Smoke the adopted launch profiles that the combined test did not boot directly (agent k=10, long1m MAXLEN 1M):
# boot each with its defaults, greedy_ref vs the c2 TP2 base (agent: expect near-identical, k changes verify shapes),
# warm decode at 16K/64K, one needle at 64K. usage: nice flock /tmp/qwen4-gpu.lock scripts/profile_smoke.sh
set -u; cd "$(dirname "$0")/.."
OUT=results/combined/smoke; mkdir -p "$OUT"
for prof in agent long1m; do
  R=$OUT/$prof; mkdir -p "$R"; NAME=muse-glimmer launch/stop.sh >/dev/null 2>&1
  echo "=== $prof $(date +%T)"
  env FORCE=1 launch/$prof.sh > "$R/launch.txt" 2>&1
  ok=0; for i in $(seq 1 180); do sleep 5; curl -sf localhost:8030/v1/models >/dev/null && { ok=1; break; }
    docker ps -q -f name=^muse-glimmer$ | grep -q . || break; done
  if [ $ok != 1 ]; then echo "  BOOT FAILED"; docker logs muse-glimmer > "$R/server.log" 2>&1; tail -20 "$R/server.log"; continue; fi
  docker logs muse-glimmer 2>&1 | grep -oE "GPU KV cache size: [0-9,]+ tokens|Maximum concurrency for [0-9,]+ tokens per request: [0-9.]+x" | sort -u | sed 's/^/  /'
  export BASE=http://127.0.0.1:8030
  nice python3 bench/greedy_ref.py compare --ref results/combined/c2/tp2_base/greedy.json --out "$R/greedy_cmp.json" 2>&1 | tail -2 | head -1 | sed 's/^/  greedy: /'
  nice python3 bench/agent_stream.py --contexts 16k,64k --reps 2 --warmup 1 --max-tokens 256 --out "$R/agent_stream.json" > "$R/agent_stream.log" 2>&1
  grep "rep " "$R/agent_stream.log" | sed 's/^/  /'
  nice python3 bench/needle.py --lengths 64000 --out "$R/needle.json" > "$R/needle.log" 2>&1; grep -i recall "$R/needle.log" | sed 's/^/  needle: /'
  docker logs muse-glimmer > "$R/server.log" 2>&1
  grep -ciE "Traceback|CUDA error|illegal memory" "$R/server.log" | sed 's/^/  error-ish lines: /'
done
NAME=muse-glimmer launch/stop.sh >/dev/null 2>&1
echo "SMOKE_DONE $(date +%T)"
