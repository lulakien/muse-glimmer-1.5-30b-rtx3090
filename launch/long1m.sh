#!/usr/bin/env bash
# long1m profile: 1M context (16-bit (fp16) KV pool ~1.5M tokens at util 0.94): fp16, Meta's INT4 codes (humming W4A16) incl. INT4 lm_head, DFlash-2 k=7, host all-reduce, prefill all-reduce overlap (pov), GQA-packed verify/drafter attention (gqa_attn), drafter trims (draftopt).
HERE=$(cd "$(dirname "$0")" && pwd)
export DTYPE=${DTYPE:-float16} SPEC=${SPEC:-dflash2} NSPEC=${NSPEC:-7} MAXLEN=${MAXLEN:-1048576} MAXSEQS=${MAXSEQS:-2}
export MODEL_DIR=${MODEL_DIR:-$HOME/data/models/muse-glimmer-1.5-30b-w4a16-lmh4-emb4}
export ATTN=${ATTN:-fi_global}
export OVERLAYS=${OVERLAYS:-hostar_ce,hostll,lmhead4,embed4,pov,gqa_attn,draftopt}
exec "$HERE/serve.sh" "$@"
