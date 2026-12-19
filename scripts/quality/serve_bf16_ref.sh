#!/usr/bin/env bash
# Meta's BF16 checkpoint as the quality reference (TP2, port 8030, container muse-glimmer). Its language-model weights
# (51.9 GiB) exceed 2x24 GB, so every 3rd decoder layer (17 of 52; 7.7 GiB per GPU) lives in pinned host RAM and is
# prefetched layer by layer (vLLM's prefetch offloader, exact: weights are copied, not approximated).
# Numerics: bf16 weights and activations everywhere (Meta's reference dtype), lm_head GEMM with fp32 output
# (head_dtype float32: removes the bf16 rounding of the logits, ~0.1 logit units at |logit| 16-20), no drafter, no
# overlays, top-64 prompt logprobs, scale-out endpoints for token-id scoring.
#   OFF=G,N   offload N of every G layers (default 3,1)
HERE=$(cd "$(dirname "$0")/../.." && pwd)
export MODEL_DIR=${MODEL_DIR:-$HOME/data/models/muse-glimmer-1.5-30b-bf16}
export SPEC=none DTYPE=bfloat16 OVERLAYS= ATTN=${ATTN:-fa} MAXLEN=${MAXLEN:-16384} UTIL=${UTIL:-0.92}
export MAXSEQS=${MAXSEQS:-2} MNBT=${MNBT:-8192} MIN_HOST_GIB=${MIN_HOST_GIB:-30}
OFF=${OFF:-3,1}
X="--offload-backend,prefetch,--offload-group-size,${OFF%,*},--offload-num-in-group,${OFF#*,},--offload-prefetch-step,1"
X="$X,--enforce-eager,--max-logprobs,64,--enable-scale-out"
[ "${HEAD_FP32:-1}" = 1 ] && X="$X,--hf-overrides,{\"head_dtype\":\"float32\"}"
export VLLM_EXTRA="$X${VLLM_EXTRA:+,$VLLM_EXTRA}"
exec "$HERE/launch/serve.sh" "$@"
