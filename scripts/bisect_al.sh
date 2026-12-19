#!/usr/bin/env bash
# Bisect the long-context acceptance-length drop seen in results/combined/c1/tp2_cand (AL ~6 -> ~4 at 16K+).
# All configs use the c1 candidate mounts; one switch group is turned off per config via EXTRA_ENV.
# usage: nice flock /tmp/qwen4-gpu.lock scripts/bisect_al.sh RUN
set -u
cd "$(dirname "$0")/.."
RUN=${1:-b1}; OUT=results/combined/$RUN; mkdir -p "$OUT"
OV=${OV:-hostar_ce,hostll,lmhead4,embed4,pov,hostar2,gqa_attn,fi_nosync,draftopt}
PF="-e,MUSE_HOSTPF=1,-e,HOSTAR_PF_BLOCKS=16,-e,HOSTAR_PF_DELAY_NS=0,-e,MUSE_HOSTPF_BYTES=4194304"
# round 1 (b1): which overlay. round 2 (b2, OV without fi_nosync): which draftopt switch (CONFIG_SET=draft).
# NOTE: values must not contain commas (serve.sh splits EXTRA_ENV on commas).
if [ "${CONFIG_SET:-}" = draft ]; then
CONFIGS=(
  "d_vocab_off|-e,MUSE_DRAFT_VOCAB="
  "d_ctxkv_off|-e,MUSE_DRAFT_CTXKV=0"
  "d_fctp_off|-e,MUSE_DRAFT_FC_TP=0"
  "d_skippad_off|-e,MUSE_DRAFT_SKIP_PAD=0"
  "d_all_off|-e,MUSE_DRAFT_VOCAB=,-e,MUSE_DRAFT_CTXKV=0,-e,MUSE_DRAFT_FC_TP=0,-e,MUSE_DRAFT_SKIP_PAD=0"
  "d_all_off_pf_off|-e,MUSE_DRAFT_VOCAB=,-e,MUSE_DRAFT_CTXKV=0,-e,MUSE_DRAFT_FC_TP=0,-e,MUSE_DRAFT_SKIP_PAD=0,-e,MUSE_HOSTPF=0,-e,HOSTAR_PF_BLOCKS=0"
)
else
CONFIGS=(
  "gqa_nodraft|-e,MUSE_GQA_KINDS=swa,full"
  "draftopt_off|-e,MUSE_DRAFT_VOCAB=,-e,MUSE_DRAFT_CTXKV=0,-e,MUSE_DRAFT_FC_TP=0,-e,MUSE_DRAFT_SKIP_PAD=0"
  "gqa_off|-e,MUSE_GQA_ATTN=0"
  "finosync_off|-e,MUSE_FI_NOSYNC=0"
)
fi
for c in "${CONFIGS[@]}"; do
  label=${c%%|*}; xe=${c#*|}; R=$OUT/$label; mkdir -p "$R"
  NAME=muse-glimmer launch/stop.sh >/dev/null 2>&1
  echo "=== $label ($xe) $(date +%T)"
  env FORCE=1 MAXLEN=300000 OVERLAYS="$OV" EXTRA_ENV="$PF,$xe" launch/general.sh > "$R/launch.txt" 2>&1
  ok=0
  for i in $(seq 1 150); do
    sleep 5
    curl -sf localhost:8030/v1/models >/dev/null && { ok=1; break; }
    docker ps -q -f name=^muse-glimmer$ | grep -q . || break
  done
  if [ $ok != 1 ]; then echo "  BOOT FAILED"; docker logs muse-glimmer > "$R/server.log" 2>&1; continue; fi
  BASE=http://127.0.0.1:8030 nice python3 bench/agent_stream.py --contexts 16k --max-tokens 256 --reps 0 --warmup 1 \
    --label "$label" --out "$R/agent_stream.json" > "$R/agent_stream.log" 2>&1
  grep "rep " "$R/agent_stream.log" | sed 's/^/  /'
  BASE=http://127.0.0.1:8030 nice python3 bench/greedy_ref.py compare --ref results/combined/c1/tp2_base/greedy.json \
    --n 256 --out "$R/greedy_cmp.json" > "$R/greedy.log" 2>&1; tail -2 "$R/greedy.log" | head -1 | sed 's/^/  greedy: /'
  docker logs muse-glimmer > "$R/server.log" 2>&1
done
NAME=muse-glimmer launch/stop.sh >/dev/null 2>&1
echo "ALL_DONE $(date +%T)"
