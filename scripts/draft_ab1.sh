#!/usr/bin/env bash
# 1-GPU DFlash-2 drafter A/B (draftopt), launch/onegpu.sh on :8031: decode_ab (tok/s, AL, step ms) +
# spec_al_bench (pooled AL, per-position) [+ greedy_ref vs REF / RECORD=1], then removes the container.
# Take the GPU lock around it.  usage: scripts/draft_ab1.sh SUFFIX "EXTRA_ENV list (comma sep)"
set -u
cd "$(dirname "$0")/.."
suf=$1; xenv=${2:-}
mkdir -p results/drafter
export BASE=http://127.0.0.1:8031
env FORCE=1 OVERLAYS=${DRAFT_OVERLAYS:-lmhead4,embed4,draftopt} ${xenv:+EXTRA_ENV=$xenv} launch/onegpu.sh >/dev/null 2>&1
ok=0
for i in $(seq 1 150); do sleep 5; curl -sf $BASE/v1/models >/dev/null && { ok=1; break; }; docker ps -q -f name=muse-glimmer-1gpu | grep -q . || break; done
if [ $ok = 1 ]; then
  python3 bench/decode_ab.py --label 1g_$suf --tokens 512 --reps 2 --c4-reps 0 --warmup 1 \
    --out results/drafter/dec1g_$suf.json > results/drafter/dec1g_$suf.log 2>&1
  python3 - "results/drafter/dec1g_$suf.json" <<'PY' | tee results/drafter/sweep1g_$suf.txt
import json,sys; d=json.load(open(sys.argv[1]))
s=d.get("sections", d)
for k,v in s.items():
    if not isinstance(v,dict) or "decode_tok_s" not in v or not isinstance(v["decode_tok_s"],dict): continue
    t=v["decode_tok_s"]["median"]; al=v["accept_len"]["median"]
    print(f"1gpu {k:18s} {t:6.1f} tok/s  AL {al:4.2f}  step {1000*al/t:5.1f} ms")
PY
  python3 bench/spec_al_bench.py --sets ${AL_SETS:-mtbench,humaneval,gsm8k,mbpp} --n ${AL_N:-16} --concurrency 1 \
    --max-tokens ${AL_MAXTOK:-384} --no-thinking --out "results/drafter/al1g_$suf.json" 2>&1 | tee "results/drafter/al1g_$suf.txt"
  if [ "${RECORD:-0}" = 1 ]; then
    python3 bench/greedy_ref.py record --out "results/drafter/greedy1g_$suf.json" > "results/drafter/greedy1g_$suf.txt" 2>&1
  elif [ -n "${REF:-}" ]; then
    python3 bench/greedy_ref.py compare --ref "$REF" --out "results/drafter/greedy1g_cmp_$suf.json" 2>&1 | tail -12 | tee "results/drafter/greedy1g_cmp_$suf.txt"
  fi
  if [ "${AGENT:-0}" = 1 ]; then
    python3 bench/agent_stream.py --contexts ${AGENT_CTX:-short,16k,64k} --reps 1 --warmup 1 --max-tokens 256 \
      --out "results/drafter/agent1g_$suf.json" > "results/drafter/agent1g_$suf.txt" 2>&1
    tail -30 "results/drafter/agent1g_$suf.txt"
  fi
  docker logs muse-glimmer-1gpu 2>&1 | grep -E "draftopt|KV cache|GiB|Error" | tail -20 > "results/drafter/log1g_$suf.txt"
else
  echo "1gpu $suf: server did not come up"; docker logs muse-glimmer-1gpu 2>&1 | tail -30
fi
docker rm -f muse-glimmer-1gpu >/dev/null 2>&1 || true
