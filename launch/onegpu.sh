#!/usr/bin/env bash
# One RTX 3090: TP1, fp16, Meta's INT4 codes (humming W4A16) incl. INT4 lm_head, DFlash-2, FlashInfer on global
# layers, GQA-packed verify/drafter attention (gqa_attn), drafter trims (draftopt). No all-reduce overlays (nothing to reduce). GPU [0] by default; the other card stays free.
HERE=$(cd "$(dirname "$0")" && pwd)
export TP=1 GPUS=${GPUS:-0} NAME=${NAME:-muse-glimmer-1gpu} PORT=${PORT:-8031}
export DTYPE=${DTYPE:-float16} SPEC=${SPEC:-dflash2} NSPEC=${NSPEC:-7} MAXLEN=${MAXLEN:-196608} UTIL=${UTIL:-0.95}
export MAXSEQS=${MAXSEQS:-4}
export MODEL_DIR=${MODEL_DIR:-$HOME/data/models/muse-glimmer-1.5-30b-w4a16-lmh4-emb4}
export ATTN=${ATTN:-fi_global}
export OVERLAYS=${OVERLAYS:-lmhead4,embed4,gqa_attn,draftopt}
exec "$HERE/serve.sh" "$@"
