#!/usr/bin/env bash
# A/B of sampled drafts on bench/agent_replay.py at Meta's sampling (T 1.0, top_p 0.95, top_k 64); one TP2 boot per setting.
# usage: flock /tmp/qwen4-gpu.lock patches/sampdraft/ab.sh ranks        both GPUs must log the same drafts, scores, tokens
#        flock /tmp/qwen4-gpu.lock patches/sampdraft/ab.sh ab ["base 0.4 0.6 base2"]   then prints compare.py's table
#   SEEDS [4] passes over the 26 single-agent turns (about 8K tokens each)   RDIR [results/sampdraft]
set -u; rc=0; cd "$(dirname "$0")/../.."
mode=${1:?ranks|ab}; R=${RDIR:-results/sampdraft}; mkdir -p "$R"
CACHE=${CACHE_DIR:-$HOME/.cache/muse-glimmer}; HERE=patches/sampdraft
export NAME=muse-glimmer BASE=http://127.0.0.1:8030
BASE_OV=${OVERLAYS:-$(sed -nE 's/^export OVERLAYS=\$\{OVERLAYS:-(.*)\}$/\1/p' launch/agent.sh)}
grep -q DRAFT_SAMPLE launch/serve.sh || { echo "apply serve.patch first"; exit 1; }
[ -n "$BASE_OV" ] || { echo "no overlay list in launch/agent.sh, set OVERLAYS"; exit 1; }

boot() {  # label, env...
  local l=$1; shift
  echo "=== $l ($*) $(date +%T)"
  env OVERLAYS="$BASE_OV" "$@" launch/agent.sh > "$R/$l.launch.txt" 2>&1 || { cat "$R/$l.launch.txt"; return 1; }
  cp logs/$NAME.last_cmd.txt "$R/$l.command.txt"
  for _ in $(seq 1 200); do
    sleep 5
    curl -sf $BASE/v1/models > /dev/null && { docker logs $NAME 2>&1 | grep -oE "\[sampdraft\].*" | sort -u; return 0; }
    docker ps -q -f name="^$NAME\$" | grep -q . || break
  done
  echo BOOT FAILED; docker logs $NAME > "$R/$l.server.log" 2>&1; docker rm -f $NAME > /dev/null 2>&1; return 1
}
finish() { docker logs $NAME > "$R/$1.server.log" 2>&1; docker rm -f $NAME > /dev/null 2>&1; }

case $mode in
  ranks)
    rm -f "$CACHE"/sampdraft.rank[01]  # never compare the logs of an earlier boot
    boot ranks DRAFT_SAMPLE=block OVERLAYS="$BASE_OV,sampdraft" EXTRA_ENV=-e,MUSE_DRAFT_RANKLOG=/root/.cache/sampdraft || exit 1
    nice python3 bench/agent_replay.py --out "$R/ranks.json" > "$R/ranks.log" 2>&1 || { tail -3 "$R/ranks.log"; rc=1; }
    finish ranks
    python3 -B $HERE/compare.py ranks "$CACHE/sampdraft.rank0" "$CACHE/sampdraft.rank1" || rc=1 ;;
  ab)
    files=()
    for s in ${2:-base 0.4 0.6 base2}; do
      case $s in
        base*) boot "$s" DRAFT_SAMPLE=greedy || exit 1 ;;
        *) boot "$s" DRAFT_SAMPLE=block OVERLAYS="$BASE_OV,sampdraft" EXTRA_ENV="-e,MUSE_DRAFT_TEMP_SCALE=$s" || exit 1 ;;
      esac
      # temperature 0 must not change
      if [ "$s" = base ]; then nice python3 bench/greedy_ref.py record --out "$R/greedy_ref.json" 2>&1 | tail -1
      elif [ -f "$R/greedy_ref.json" ]; then
        nice python3 bench/greedy_ref.py compare --ref "$R/greedy_ref.json" --out "$R/$s.greedy.json" 2>&1 | tail -3; fi
      nice python3 bench/agent_replay.py --seeds "${SEEDS:-4}" --out "$R/$s.json" > "$R/$s.log" 2>&1 || {
        tail -3 "$R/$s.log"; finish "$s"; exit 1; }
      finish "$s"; files+=("$R/$s.json")
    done
    python3 -B $HERE/compare.py "${files[@]}" || rc=1 ;;
  *) echo "ranks|ab"; exit 1 ;;
esac
echo "DONE $(date +%T)"; exit $rc
