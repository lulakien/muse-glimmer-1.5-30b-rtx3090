#!/usr/bin/env bash
# general profile (2 GPUs): fp16, Meta's INT4 codes (humming W4A16) incl. INT4 lm_head and embedding, DFlash-2 with a
# draft length of 3-15 picked every step (adaptk), INT8 Hadamard MLP GEMMs in prefill (had8), 262K context, 8 sequences.
# patches/README.md explains the overlays; every value below can be overridden from the environment
# (another NSPEC also needs a matching MUSE_ADAPTK, patches/adaptk/env).
HERE=$(cd "$(dirname "$0")" && pwd)
export DTYPE=${DTYPE:-float16} SPEC=${SPEC:-dflash2} MAXLEN=${MAXLEN:-262144}
export MODEL_DIR=${MODEL_DIR:-$HOME/data/models/muse-glimmer-1.5-30b-w4a16-lmh4-emb4}
# adaptk replaces the schedule, but vLLM only prepares several draft lengths when there is one. NSPEC = the longest
export NSPEC=${NSPEC:-15} SPEC_SCHEDULE=${SPEC_SCHEDULE-[[1,8,15]]}
# requests with temperature > 0 get sampled drafts, verified as a block (same output distribution, more accepted tokens)
export DRAFT_SAMPLE=${DRAFT_SAMPLE:-block}
# prefill in 3,840-token chunks: 1-2% faster than 4,096 (parts of 1,920 rows fill the GEMMs better) and a 1.7% larger KV pool
# (2,048: ~8% slower prefill, larger KV pool, half the pause per chunk for other streams);
# how many decode steps run between two chunks: MUSE_PS_STEPS (patches/prefillsched/env)
export MNBT=${MNBT:-3840}
# reuse cached prompts in steps of 128 tokens (vLLM multiplies its block size by 4 here; its default gives 256)
export BLOCK_SIZE=${BLOCK_SIZE:-32}
# CUDA graphs up to 128 rows (8 streams x 16); larger steps are prefill, which overlaps its all-reduces only outside graphs
export CG_MAX=${CG_MAX:-128}
export ATTN=${ATTN:-fa}
export OVERLAYS=${OVERLAYS:-hostar_ce,hostll,hostp7,lmhead4,embed4,mgfuse,pov,gqa_attn,draftopt,had8,tiles,adaptk,segtok,prefillsched,keepans,sampdraft,keepmsg}
exec "$HERE/serve.sh" "$@"
