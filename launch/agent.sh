#!/usr/bin/env bash
# agent profile: fp16, Meta's INT4 codes (humming W4A16) incl. INT4 lm_head, DFlash-2 k=10, host all-reduce, prefill all-reduce overlap (pov), GQA-packed verify/drafter attention (gqa_attn), drafter trims (draftopt).
HERE=$(cd "$(dirname "$0")" && pwd)
export DTYPE=${DTYPE:-float16} SPEC=${SPEC:-dflash2} NSPEC=${NSPEC:-10} MAXLEN=${MAXLEN:-262144}
export MODEL_DIR=${MODEL_DIR:-$HOME/data/models/muse-glimmer-1.5-30b-w4a16-lmh4-emb4}
export ATTN=${ATTN:-fi_global}
export OVERLAYS=${OVERLAYS:-hostar_ce,hostll,lmhead4,embed4,pov,gqa_attn,draftopt}
exec "$HERE/serve.sh" "$@"
