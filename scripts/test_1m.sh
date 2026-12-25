#!/usr/bin/env bash
# Real ~1M-token prompt on launch/long1m.sh: needle retrieval (cold prefill) + warm coding follow-up at 1M context.
# usage: nice flock /tmp/qwen4-gpu.lock scripts/test_1m.sh [TOKENS]
set -u; cd "$(dirname "$0")/.."
T=${1:-1000000}; R=${RDIR:-results/long1m_probe}; mkdir -p "$R"
NAME=muse-glimmer launch/stop.sh >/dev/null 2>&1
echo "=== long1m boot $(date +%T)"
FORCE=1 launch/long1m.sh > "$R/launch.txt" 2>&1
ok=0; for i in $(seq 1 180); do sleep 5; curl -sf localhost:8030/v1/models >/dev/null && { ok=1; break; }
  docker ps -q -f name=^muse-glimmer$ | grep -q . || break; done
[ $ok = 1 ] || { echo BOOT FAILED; docker logs muse-glimmer > "$R/server.log" 2>&1; exit 1; }
cp logs/muse-glimmer.last_cmd.txt "$R/command.txt" 2>/dev/null
docker logs muse-glimmer 2>&1 | grep -oE "GPU KV cache size: [0-9,]+ tokens|Maximum concurrency for [0-9,]+ tokens per request: [0-9.]+x" | sort -u
python3 bench/telemetry.py --out "$R/telemetry.csv" --interval 2 > /dev/null 2>&1 & TEL=$!
echo "=== probe $T tokens $(date +%T)"
BASE=http://127.0.0.1:8030 nice python3 bench/long_probe.py --tokens "$T" --out "$R/probe_$T.json" 2>&1 | tee "$R/probe_$T.log"
kill $TEL 2>/dev/null
docker logs muse-glimmer > "$R/server.log" 2>&1
grep -ciE "Traceback|CUDA error|illegal memory|out of memory" "$R/server.log" | sed 's/^/error-ish lines: /'
NAME=muse-glimmer launch/stop.sh >/dev/null 2>&1
echo "DONE $(date +%T)"
