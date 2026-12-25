#!/usr/bin/env bash
# Concurrent coding agents, agentic pattern: each starts from a cold 64K prompt, then grows by 8K-token tool results
# per turn with 256-token answers. One boot; scenarios run back to back (default: 1 agent, then 5 agents).
# usage: [JOIN=64000] nice flock /tmp/qwen4-gpu.lock scripts/multi_agent.sh LABEL [PROFILE] ["1 5"]
set -u; cd "$(dirname "$0")/.."
label=${1:-multi1}; prof=${2:-agent}; scen=${3-1 5}; R=results/$label; mkdir -p "$R"
NAME=muse-glimmer launch/stop.sh >/dev/null 2>&1
echo "=== $prof boot $(date +%T)"
FORCE=1 launch/$prof.sh > "$R/launch.txt" 2>&1
ok=0; for i in $(seq 1 180); do sleep 5; curl -sf localhost:8030/v1/models >/dev/null && { ok=1; break; }
  docker ps -q -f name=^muse-glimmer$ | grep -q . || break; done
[ $ok = 1 ] || { echo BOOT FAILED; docker logs muse-glimmer > "$R/server.log" 2>&1; tail -5 "$R/server.log"; exit 1; }
cp logs/muse-glimmer.last_cmd.txt "$R/command.txt" 2>/dev/null
docker logs muse-glimmer 2>&1 | grep -oE "GPU KV cache size: [0-9,]+ tokens" | sort -u
python3 bench/telemetry.py --out "$R/telemetry.csv" --interval 2 > /dev/null 2>&1 & TEL=$!
for n in $scen; do
  agents=$(python3 -c "print(','.join(['64000']*$n))")
  echo "=== $n agent(s) $(date +%T)"
  BASE=http://127.0.0.1:8030 nice python3 bench/multi_agent.py --agents "$agents" --out "$R/agents$n.json" > "$R/agents$n.log" 2>&1
  grep -E "turn|wall|ERROR" "$R/agents$n.log"
done
if [ -n "${JOIN:-}" ]; then  # one agent decodes while a second one loads a cold JOIN-token prompt
  echo "=== join $JOIN $(date +%T)"
  BASE=http://127.0.0.1:8030 nice python3 bench/concurrency.py --levels 1 --join-tokens "$JOIN" --out "$R/join.json" > "$R/join.log" 2>&1
  tail -4 "$R/join.log"
fi
kill $TEL 2>/dev/null
docker logs muse-glimmer > "$R/server.log" 2>&1
grep -ciE "Traceback|CUDA error|illegal memory|out of memory" "$R/server.log" | sed 's/^/error-ish lines: /'
NAME=muse-glimmer launch/stop.sh >/dev/null 2>&1
echo "DONE $(date +%T)"
