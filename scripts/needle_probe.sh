#!/usr/bin/env bash
# usage: scripts/needle_probe.sh LABEL LAUNCHER PORT LENGTHS REPS "ENV=..."  (takes the GPU lock)
cd "$(dirname "$0")/.."
label=$1; L=$2; port=$3; lens=$4; reps=$5; envs=$6
flock /tmp/qwen4-gpu.lock bash -c "
env FORCE=1 $envs launch/$L.sh >/dev/null 2>&1
for i in \$(seq 1 150); do sleep 5; curl -sf localhost:$port/v1/models >/dev/null && break; done
BASE=http://127.0.0.1:$port python3 bench/needle.py --lengths $lens --reps $reps --max-tokens 1024 --out results/needle_probe/$label.json 2>&1 | grep recall | sed 's/^/$label /'
docker rm -f muse-glimmer-1gpu >/dev/null 2>&1; [ $L = onegpu ] || docker rm -f muse-glimmer >/dev/null 2>&1"
