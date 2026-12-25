#!/usr/bin/env bash
# long1m profile (2 GPUs): general.sh with 1,048,576 tokens of context for 2 sequences. 2,048-token prefill chunks keep
# the KV pool well above 1M tokens.
# FlashInfer on the 13 global layers: slower than FlashAttention below ~200K tokens, but 23 instead of 37 ms per step at 1M
export ATTN=${ATTN:-fi_global}
export MAXLEN=${MAXLEN:-1048576} MAXSEQS=${MAXSEQS:-2} MNBT=${MNBT:-2048}
exec "$(cd "$(dirname "$0")" && pwd)/general.sh" "$@"
