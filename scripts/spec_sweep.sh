#!/usr/bin/env bash
# usage: scripts/spec_sweep.sh "7 11" [extra env]   -> results/spec/df<k>.json (c1 only)
cd "$(dirname "$0")/.."
for k in $1; do
  env DTYPE=float16 SPEC=dflash2 NSPEC=$k MAXLEN=131072 FORCE=1 ${2:-} launch/serve.sh >/dev/null 2>&1
  for i in $(seq 1 150); do sleep 5; curl -sf localhost:8030/v1/models >/dev/null && break; docker ps -q -f name=muse-glimmer | grep -q . || { echo "k=$k DIED"; continue 2; }; done
  python3 bench/decode_ab.py --label df$k --tokens 512 --reps 2 --c4-reps 0 --warmup 1 --out results/spec/df$k${3:-}.json > results/spec/df$k${3:-}.log 2>&1
  python3 - "$k" "results/spec/df$k${3:-}.json" <<'PY'
import json,sys; d=json.load(open(sys.argv[2]))
s=d.get("sections", d)
for k,v in s.items():
    if not isinstance(v,dict) or "decode_tok_s" not in v or not isinstance(v["decode_tok_s"],dict): continue
    t=v["decode_tok_s"]["median"]; al=v["accept_len"]["median"]
    print(f"k={sys.argv[1]} {k:18s} {t:6.1f} tok/s  AL {al:4.2f}  step {1000*al/t:5.1f} ms")
PY
done
