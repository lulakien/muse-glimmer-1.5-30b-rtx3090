#!/usr/bin/env bash
# One RTX 3090: TP1, fp16, Meta's INT4 codes (humming W4A16) incl. INT4 lm_head and embedding, DFlash-2 with a draft
# length picked every step (adaptk, own step-time table), INT8 Hadamard MLP GEMMs in prefill (had8, through pov's prefill
# forward in one part). No all-reduce overlays (nothing to reduce). GPU 0 by default; the other card stays free.
HERE=$(cd "$(dirname "$0")" && pwd)
export TP=1 GPUS=${GPUS:-0} NAME=${NAME:-muse-glimmer-1gpu} PORT=${PORT:-8031}
export DTYPE=${DTYPE:-float16} SPEC=${SPEC:-dflash2} MAXLEN=${MAXLEN:-262144} UTIL=${UTIL:-0.95} MAXSEQS=${MAXSEQS:-4}
export NSPEC=${NSPEC:-15} SPEC_SCHEDULE=${SPEC_SCHEDULE-[[1,4,15]]} DRAFT_SAMPLE=${DRAFT_SAMPLE:-block}
export MODEL_DIR=${MODEL_DIR:-$HOME/data/models/muse-glimmer-1.5-30b-w4a16-lmh4-emb4}
export ATTN=${ATTN:-fa} MNBT=${MNBT:-2048} BLOCK_SIZE=${BLOCK_SIZE:-32}
export OVERLAYS=${OVERLAYS:-lmhead4,embed4,mgfuse,pov,gqa_attn,draftopt,had8,tiles,adaptk,segtok,prefillsched,keepans,sampdraft,keepmsg}
# vLLM keeps ~1 GiB free for a prompt-logprobs request; without logprobs that memory goes to the KV pool. The quality
# benches (greedy_ref, logprob_ref, nll, kl_ref) need VLLM_EXTRA= (empty).
export VLLM_EXTRA=${VLLM_EXTRA---max-logprobs,0}
# MUSE_GQA_QMAX=64: above that FlashAttention is as fast on one GPU (each KV head serves twice the query heads)
export EXTRA_ENV="-e,MUSE_POV_SPLITS=1,-e,MUSE_POV_ATTN_SPLIT=0,-e,MUSE_POV_MIN_TOKENS=768,-e,MUSE_ADAPTK_TABLE=/adaptk/steptable_1gpu.json,-e,MUSE_GQA_QMAX=64${EXTRA_ENV:+,$EXTRA_ENV}"
exec "$HERE/serve.sh" "$@"
