#!/usr/bin/env bash
# Decode + agent-stream numbers for one launch profile with its defaults (README table).
# usage: nice flock /tmp/qwen4-gpu.lock scripts/profile_bench.sh PROFILE LABEL [CONTEXTS]
set -u; cd "$(dirname "$0")/.."
prof=$1; label=$2; ctx=${3:-short,16k,64k,131k}; R=results/$label; mkdir -p "$R"
port=8030; name=muse-glimmer; [ "$prof" = onegpu ] && { port=8031; name=muse-glimmer-1gpu; }
NAME=$name launch/stop.sh >/dev/null 2>&1
echo "=== $prof -> $R $(date +%T)"
env FORCE=1 MAXLEN=${MAXLEN:-} launch/$prof.sh > "$R/launch.txt" 2>&1
ok=0; for i in $(seq 1 180); do sleep 5; curl -sf localhost:$port/v1/models >/dev/null && { ok=1; break; }
  docker ps -q -f name=^$name$ | grep -q . || break; done
[ $ok = 1 ] || { echo BOOT FAILED; docker logs $name > "$R/server.log" 2>&1; exit 1; }
cp logs/$name.last_cmd.txt "$R/command.txt" 2>/dev/null
export BASE=http://127.0.0.1:$port
nice python3 bench/decode_ab.py --label "$label" --out "$R/decode_ab.json" > "$R/decode_ab.log" 2>&1; tail -3 "$R/decode_ab.log"
nice python3 bench/agent_stream.py --contexts "$ctx" --label "$label" --out "$R/agent_stream.json" > "$R/agent_stream.log" 2>&1
grep "rep " "$R/agent_stream.log"
docker logs $name > "$R/server.log" 2>&1
NAME=$name launch/stop.sh >/dev/null 2>&1
echo "done $(date +%T)"
