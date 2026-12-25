#!/usr/bin/env bash
# Boot one server config and run selected measurements into results/w4a8/<label>/ (run under ONE flock hold;
# removes its container at the end). usage: tests/w4a8_ab.sh LABEL PROFILE "ENV=... ENV=..." "modes"
#   PROFILE: general (TP2, :8030) | onegpu (GPU 0, :8031)
#   modes (space separated): ttft ttft128 needle needle128 nll lp tool greedyrec greedycmp decode kl
set -u; cd "$(dirname "$0")/.."
label=$1; profile=$2; envs=$3; modes=$4
R=${RDIR:-results/w4a8}/$label; mkdir -p "$R"
if [ "$profile" = onegpu ]; then export NAME=muse-glimmer-1gpu BASE=http://127.0.0.1:8031; PORT=8031
else export NAME=muse-glimmer BASE=http://127.0.0.1:8030; PORT=8030; fi
echo "=== $label [$profile] ($envs) modes='$modes' $(date +%T)"
docker rm -f "$NAME" >/dev/null 2>&1
env FORCE=1 $envs launch/$profile.sh > "$R/launch.txt" 2>&1
ok=0
for i in $(seq 1 200); do
  sleep 5
  curl -sf localhost:$PORT/v1/models >/dev/null && { ok=1; break; }
  docker ps -q -f name="$NAME" | grep -q . || break
done
if [ $ok != 1 ]; then echo BOOT FAILED; docker logs "$NAME" > "$R/server.log" 2>&1; docker rm -f "$NAME" >/dev/null 2>&1; exit 1; fi
echo "$envs" > "$R/config.env"; cp "logs/$NAME.last_cmd.txt" "$R/command.txt"
echo "booted $(date +%T)"
docker logs "$NAME" 2>&1 | grep -oE "GPU KV cache size: [0-9,]+ tokens|\[(w4a8|had8)\][^$]*|Model loading took[^$]*" | sort -u | head -6
nvidia-smi --query-gpu=index,memory.used,clocks.sm --format=csv,noheader | tr '\n' ' '; echo
for m in $modes; do case $m in
  ttft) nice python3 bench/agent_stream.py --contexts 16k,64k --reps 1 --warmup 1 --max-tokens 128 --out "$R/ttft.json" > "$R/ttft.log" 2>&1; grep -E "cold|warm" "$R/ttft.log" | tail -6 ;;
  ttft2) nice python3 bench/agent_stream.py --contexts 16k,64k --reps 2 --warmup 1 --max-tokens 128 --out "$R/ttft2.json" > "$R/ttft2.log" 2>&1; grep -E "cold|warm" "$R/ttft2.log" | tail -8 ;;
  needle) nice python3 bench/needle.py --lengths 16000,64000,128000 --out "$R/needle.json" > "$R/needle.log" 2>&1; grep -iE "recall|[0-9]/3" "$R/needle.log" | tail -4 ;;
  needle16) nice python3 bench/needle.py --lengths 16000,64000 --out "$R/needle.json" > "$R/needle.log" 2>&1; grep -iE "recall|[0-9]/3" "$R/needle.log" | tail -3 ;;
  nll) nice python3 bench/nll.py --out "$R/nll.json" > "$R/nll.log" 2>&1; tail -2 "$R/nll.log" ;;
  lp) nice python3 bench/logprob_ref.py compare --ref results/ab_dtype/lp_bf16.json --out "$R/lp.json" > "$R/lp.log" 2>&1; tail -3 "$R/lp.log" ;;
  tool) nice python3 bench/toolcall_parity.py --out "$R/toolcall.json" > "$R/toolcall.log" 2>&1; tail -2 "$R/toolcall.log" ;;
  greedyrec) nice python3 bench/greedy_ref.py record --out "$R/greedy.json" 2>&1 | tail -1 ;;
  greedycmp) nice python3 bench/greedy_ref.py compare --ref "$GREF" --out "$R/greedy_cmp.json" 2>&1 | tail -3 ;;
  decode) nice python3 bench/decode_ab.py --out "$R/decode.json" > "$R/decode.log" 2>&1; tail -4 "$R/decode.log" ;;
  kl) nice python3 bench/kl_ref.py compare --label "w4a8_$label" > "$R/kl.log" 2>&1; tail -6 "$R/kl.log" ;;
  tcids|tcchat|tcidle) nice python3 bench/turn_cache.py ${m#tc} --out "$R/$m.json" 2>&1 | tee "$R/$m.log" | cut -c1-260 ;;
  adaptab) nice python3 tests/adaptk_ab.py --modefile ~/.cache/muse-glimmer/adaptk_mode --out "$R/adaptab" --reps "${REPS:-1}" --modes "${MODES:-auto,11/7,7/3}" 2>&1 | tail -32 ;;
  calib) nice python3 tests/adaptk_calib.py | tail -1 ;;
  replay|replay1) nice python3 bench/agent_replay.py --seeds $([ $m = replay ] && echo "${SEEDS:-1}" || echo 1) --out "$R/replay.json" > "$R/replay.log" 2>&1; python3 - "$R/replay.json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1])); d = d.get("result", d)
for k in ("solo", "copy_probe", "three_agents"):
    t = d[k]; print(k, " ".join(f"{r} {t[r]['tok_s']:.0f} tok/s ({t[r]['tok_per_step']:.2f}/step)" for r in ("reasoning", "reply", "call") if r in t),
                    "warm ttft", (t.get("ttft_warm_s") or {}).get("p50"), "std turn ms", t.get("std_turn_ms"), "turns", t["turns"])
PY
  ;;
  turn) nice python3 bench/turn_ttft.py --out "$R/turn.json" 2>&1 | tee "$R/turn.log" ;;
  cold) nice python3 bench/agent_stream.py --contexts 16k,64k --reps 1 --warmup 0 --max-tokens 256 --out "$R/cold.json" > "$R/cold.log" 2>&1; grep -E "cold|warm" "$R/cold.log" | tail -8 | cut -c1-220 ;;
  cold131) nice python3 bench/agent_stream.py --contexts 131k --reps 1 --warmup 0 --max-tokens 256 --out "$R/cold131.json" > "$R/cold131.log" 2>&1; grep -E "cold|warm" "$R/cold131.log" | tail -3 | cut -c1-220 ;;
  needle250) nice python3 bench/needle.py --lengths 250000 --out "$R/needle250.json" > "$R/needle250.log" 2>&1; grep -iE "recall|[0-9]/3" "$R/needle250.log" | tail -3 ;;
  needle131) nice python3 bench/needle.py --lengths 131000 --out "$R/needle131.json" > "$R/needle131.log" 2>&1; grep -iE "recall|[0-9]/3" "$R/needle131.log" | tail -3 ;;
  agents5) nice python3 bench/multi_agent.py --agents 64000,64000,64000,64000,64000 --out "$R/agents5.json" > "$R/agents5.log" 2>&1; tail -14 "$R/agents5.log" ;;
  stats) docker logs "$NAME" 2>&1 | grep -E "\[(w4a8|had8|pov)\]" | tail -5 ;;
esac; done
docker logs "$NAME" > "$R/server.log" 2>&1
docker rm -f "$NAME" >/dev/null 2>&1
echo "done $(date +%T)"
