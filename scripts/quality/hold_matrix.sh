#!/usr/bin/env bash
# GPU hold 3: score the served configs against data/quality/ref_bf16.npz. Run inside flock.
#   CONFIGS="default default_c4 default_rerun bf16act kvfp8 w4a16bf16head onegpu"  (subset via env)
cd "$(dirname "$0")/../.."
source scripts/quality/lib.sh
trap 'docker rm -f muse-glimmer muse-glimmer-1gpu >/dev/null 2>&1' EXIT
CONFIGS=${CONFIGS:-"default default_rerun bf16act kvfp8 w4a16bf16head onegpu"}
SX=--enable-scale-out
boot() {  # boot NAME PORT LAUNCHER ENV...
  local name=$1 port=$2 launcher=$3; shift 3
  docker rm -f muse-glimmer muse-glimmer-1gpu >/dev/null 2>&1
  env FORCE=1 VLLM_EXTRA=$SX "$@" "$launcher" >/dev/null || return 1
  q_wait "$port" "$name"
}
cmp() {  # cmp LABEL PORT [extra kl_ref args]
  local label=$1 port=$2; shift 2
  nice python3 -B bench/kl_ref.py compare --label "$label" --base-url "http://127.0.0.1:$port" --quiet "$@" \
    2>&1 | tail -40
}
for c in $CONFIGS; do
  echo "=== $c $(date +%T)"; q_mem
  case $c in
    default)       boot muse-glimmer 8030 launch/general.sh SPEC=none && cmp default 8030 --note "general.sh SPEC=none" \
                   && cmp default_c4 8030 --concurrency 4 --note "general.sh SPEC=none, 4 docs in flight (batch-noise A/A)" \
                   && nice python3 -B bench/kl_ref.py compare --ref results/quality/selfref_general_dflash.npz \
                        --label specnone_vs_dflash --quiet --note "SPEC=none server vs top-20 record of the DFlash-2 server" | tail -8 ;;
    default_rerun) boot muse-glimmer 8030 launch/general.sh SPEC=none && cmp default_rerun 8030 --note "general.sh SPEC=none, 2nd boot (restart A/A)" ;;
    bf16act)       boot muse-glimmer 8030 launch/general.sh SPEC=none DTYPE=bfloat16 && cmp bf16act 8030 --note "general.sh SPEC=none DTYPE=bfloat16" ;;
    kvfp8)         { boot muse-glimmer 8030 launch/general.sh SPEC=none KV=fp8 && cmp kvfp8 8030 --note "general.sh SPEC=none KV=fp8"; } \
                   || { echo "kvfp8 with fi_global failed; trying ATTN=fi"; boot muse-glimmer 8030 launch/general.sh SPEC=none KV=fp8 ATTN=fi \
                        && cmp kvfp8 8030 --note "general.sh SPEC=none KV=fp8 ATTN=fi"; } ;;
    w4a16bf16head) boot muse-glimmer 8030 launch/general.sh SPEC=none MODEL_DIR=$HOME/data/models/muse-glimmer-1.5-30b-w4a16 OVERLAYS=hostar_ce,hostll \
                   && cmp w4a16bf16head 8030 --note "general.sh SPEC=none MODEL_DIR=...-w4a16 OVERLAYS=hostar_ce,hostll (BF16 lm_head + embedding, fp16 act)" ;;
    default_k64)   SX=--enable-scale-out,--max-logprobs,64 boot muse-glimmer 8030 launch/general.sh SPEC=none \
                   && cmp default_k64 8030 --k 64 --note "general.sh SPEC=none --max-logprobs 64, K=64 support (estimator check)" ;;
    onegpu)        boot muse-glimmer-1gpu 8031 launch/onegpu.sh SPEC=none && cmp onegpu 8031 --note "onegpu.sh SPEC=none" ;;
    *) echo "unknown config $c" ;;
  esac
done
docker rm -f muse-glimmer muse-glimmer-1gpu >/dev/null 2>&1
q_mem
