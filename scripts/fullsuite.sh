#!/usr/bin/env bash
# Boot one server config and run the full bench suite (bench/run_suite.sh) into results/<label>/.
# usage: scripts/fullsuite.sh LABEL "ENV=... ENV=..."   (holds /tmp/qwen4-gpu.lock while running)
set -u
HERE=$(cd "$(dirname "$0")/.." && pwd)
cd "$HERE"
label=$1; envs=$2
exec 9>/tmp/qwen4-gpu.lock; flock 9
R=results/$label; mkdir -p "$R"
echo "=== $label ($envs) $(date +%T)"
launch/stop.sh >/dev/null 2>&1
env FORCE=1 $envs launch/${PROFILE:-serve}.sh > "$R/launch.txt" 2>&1
for i in $(seq 1 120); do
  sleep 5
  curl -sf localhost:8030/v1/models >/dev/null && break
  docker ps -q -f name=muse-glimmer | grep -q . || { echo BOOT FAILED; docker logs muse-glimmer > "$R/server.log" 2>&1; exit 1; }
done
echo "$envs" > "$R/config.env"
cp logs/muse-glimmer.last_cmd.txt "$R/command.txt" 2>/dev/null
CONTEXTS=${CONTEXTS:-short,16k,64k,131k,262k} NEEDLES=${NEEDLES:-16000,64000,128000,250000} \
  DECODE_REPS=${DECODE_REPS:-5} bash bench/run_suite.sh "$label" > "$R/suite_stdout.log" 2>&1
docker logs muse-glimmer > "$R/server.log" 2>&1
echo "  done $(date +%T)"; tail -3 "$R/suite_stdout.log"
