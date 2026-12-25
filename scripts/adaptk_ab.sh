#!/usr/bin/env bash
# [adaptk] calibrate the step-time table, then compare auto with fixed draft lengths. Two GPUs, one boot per phase.
# usage: nice flock /tmp/qwen4-gpu.lock scripts/adaptk_ab.sh calib|ab [LABEL]
#   calib  KS [3/7/11/15] in turn, 1-8 streams (~5 min with the boot); writes results/LABEL/steptable.json.
#          Read it, then copy it to patches/adaptk/steptable.json.
#   ab     auto, 11/7, 15/3 and 7/3 in one boot, REPS [2] repeats (~30 min), then greedy_ref; prints a verdict
# OVERLAYS (environment) overrides the overlay set; it must hold draftopt and adaptk. Stops only the server it started.
set -euo pipefail; cd "$(dirname "$0")/.."
phase=${1:?calib or ab}; R=results/${2:-adaptk_$phase}; CACHE=${CACHE_DIR:-$HOME/.cache/muse-glimmer}
export NAME=muse-glimmer BASE=http://127.0.0.1:8030
docker ps -q -f "name=^$NAME\$" | grep -q . && { echo "$NAME is running; stop it first"; exit 1; }
mkdir -p "$R" "$CACHE"
export NSPEC=15 SPEC_SCHEDULE="[[1,8,15]]"
[ -z "${OVERLAYS:-}" ] || export OVERLAYS  # default: the overlays of launch/general.sh
LOG=adaptk_$phase.$(date +%s).jsonl
XE=-e,MUSE_ADAPTK_LOG=/root/.cache/$LOG
case $phase in
  # cycle mode does not use the table; this one only passes the check that every K has a column
  calib) KS=${KS:-3/7/11/15}; python3 - "$CACHE/adaptk_boot.json" "$KS" <<'PY'
import json, sys
json.dump({"ms": {n: {k: 1 for k in sys.argv[2].split("/")} for n in range(1, 9)}}, open(sys.argv[1], "w"))
PY
     XE+=,-e,MUSE_ADAPTK=$KS,-e,MUSE_ADAPTK_MODE=cycle,-e,MUSE_ADAPTK_TABLE=/root/.cache/adaptk_boot.json ;;
  ab) echo 11/7 > "$CACHE/adaptk_mode"; XE+=,-e,MUSE_ADAPTK_MODEFILE=/root/.cache/adaptk_mode ;;
  *) echo "calib or ab"; exit 1 ;;
esac
EXTRA_ENV=$XE launch/general.sh > "$R/launch.txt" 2>&1 || { tail -3 "$R/launch.txt"; exit 1; }
trap 'docker logs $NAME > "$R/server.log" 2>&1 || true; launch/stop.sh > /dev/null 2>&1 || true' EXIT
ok=0; for i in $(seq 1 180); do sleep 5; curl -sf "$BASE/v1/models" > /dev/null && { ok=1; break; }
  docker ps -q -f "name=^$NAME\$" | grep -q . || break; done
[ $ok = 1 ] || { echo BOOT FAILED; docker logs "$NAME" 2>&1 | tail -5; exit 1; }
docker logs "$NAME" 2>&1 | grep -oE "GPU KV cache size: [0-9,]+ tokens|Graph capturing finished.*|\[adaptk\] draft.*|\[draftopt\] drafter width.*" | sort -u || true
if [ "$phase" = calib ]; then
  nice python3 tests/adaptk_calib.py
  python3 tests/adaptk_calib.py --fit "$CACHE/$LOG" --out "$R/steptable.json" | tee "$R/table.txt"
else
  nice python3 tests/adaptk_ab.py --modefile "$CACHE/adaptk_mode" --out "$R" --reps "${REPS:-2}" | tee "$R/summary.txt"
fi
