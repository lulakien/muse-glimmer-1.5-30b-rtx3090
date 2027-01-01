#!/usr/bin/env bash
# Muse Glimmer 1.5 30B on 2x RTX 3090: Meta's QAD INT4 codes served as humming W4A16 (quant/convert_humming.py),
# TP2 over PCIe (no NVLink/P2P). Separate container/port/cache from the Qwen4 and Inkling servers.
#
# usage: launch/serve.sh [extra vLLM flags]
# env (defaults in brackets):
#   NAME [muse-glimmer]  PORT [8030]  GPUS [0,1]  TP [2]
#   MODEL_DIR [~/data/models/muse-glimmer-1.5-30b-w4a16]
#   SPEC [none]      none | dflash2 (Meta's DFlash-2 assistant at DRAFT_DIR, NSPEC draft tokens)
#   DRAFT_DIR [~/data/models/muse-glimmer-1.5-30b-dflash2-w4a16]  NSPEC [15]
#   SPEC_SCHEDULE [] draft tokens by number of running requests, e.g. "[[1,1,10],[2,8,7]]" (NSPEC is the maximum)
#   DRAFT_SAMPLE [greedy]  block = sampled drafts + block verification for requests with temperature > 0 (same output
#                    distribution; overlay sampdraft sharpens the drafts)
#   KV [auto]        auto = BF16 KV; fp8 = --kv-cache-dtype fp8
#   ATTN [fa]        fa = FlashAttention-2 everywhere; fi = FlashInfer everywhere; fi_global = FlashInfer on the 13
#                    global layers, FA2 on the 39 SWA layers
#   DTYPE []         e.g. float16 (default: checkpoint dtype, bf16)
#   PREFILL_INTERVAL [1]  vLLM: while others decode, run a prefill chunk only every Nth step; vLLM ignores it while any
#                         request waits, overlay prefillsched replaces it (MUSE_PS_STEPS)
#   ADMIT_WINDOW [0]      vLLM: waiting requests with a cached prefix go ahead of cold ones within this window
#   RETAIN [0]            256 = keep sliding-window prefix-cache blocks everywhere, not only at prompt ends: up to 4x the
#                         cache space per idle token. Overlay keepans reuses the previous answer without that cost
#   MAXLEN [262144]  UTIL [0.94]  MAXSEQS [8]  MNBT []  CG_MAX []  BLOCK_SIZE []
#   TEXT_ONLY [1]    1 = --language-model-only; 0 = images too, at most IMAGES [4] per request. The image encoder takes GPU
#                    memory from the KV pool. Check it with tests/vision_check.py
#   OVERLAYS []      opt-in patch names under patches/ (patches/<name>/mounts.txt: "<file> <abs path in image>")
#   EXTRA_ENV []     extra "-e K=V" docker args (comma/space separated)   VLLM_EXTRA [] extra vLLM flags (comma sep)
#   RUST_FE [0]      the Rust frontend lacks the muse_glimmer tool/reasoning profile; keep 0
#   FORCE=1 skips the busy-GPU check   DRY_RUN=1 prints the docker command
set -euo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd)
source "$HERE/launch/image.env"
NAME=${NAME:-muse-glimmer}
PORT=${PORT:-8030}
GPUS=${GPUS:-0,1}
TP=${TP:-2}
MODEL_DIR=${MODEL_DIR:-$HOME/data/models/muse-glimmer-1.5-30b-w4a16}
CACHE_DIR=${CACHE_DIR:-$HOME/.cache/muse-glimmer}
mkdir -p "$CACHE_DIR"

ARGS=(--served-model-name muse-glimmer-1.5-30b --trust-remote-code
      --tensor-parallel-size "$TP" --disable-custom-all-reduce
      --max-model-len "${MAXLEN:-262144}" --gpu-memory-utilization "${UTIL:-0.94}" --max-num-seqs "${MAXSEQS:-8}"
      --enable-prefix-caching --enable-prompt-tokens-details
      --enable-auto-tool-choice --tool-call-parser muse_glimmer --reasoning-parser muse_glimmer)
[ "${TEXT_ONLY:-1}" = 1 ] && ARGS+=(--language-model-only) || ARGS+=(--limit-mm-per-prompt "{\"image\":${IMAGES:-4},\"video\":0}")
case "${KV:-auto}" in auto) ;; fp8) ARGS+=(--kv-cache-dtype fp8) ;; *) echo "KV=auto|fp8"; exit 1 ;; esac
ARGS+=(--prefill-schedule-interval "${PREFILL_INTERVAL:-1}" --prefix-cache-retention-interval "${RETAIN:-0}"
       --cache-aware-admission-window "${ADMIT_WINDOW:-0}" --cache-aware-admission-threshold 0)
# At boot vLLM test-renders the chat template without knowing Meta's training-only {% generation %} tag, fails, and then
# folds every inline system message of a /v1/messages client (Claude Code's reminders) into the first system prompt:
# each one empties the prefix cache for the whole conversation. Serve the same template without the two tag lines.
if [ -f "$MODEL_DIR/chat_template.jinja" ]; then
  sed -E '/^ *\{%-? *(end)?generation *-?%\} *$/d' "$MODEL_DIR/chat_template.jinja" > "$CACHE_DIR/chat_template.serve.jinja"
  ARGS+=(--chat-template /root/.cache/chat_template.serve.jinja)
fi
[ -n "${DTYPE:-}" ] && ARGS+=(--dtype "$DTYPE")
case "${ATTN:-fa}" in   # FA2 re-reads KV once per query head on multi-token (spec verify) decode -> slow at long context
  fa) ;;
  fi) ARGS+=(--attention-backend FLASHINFER) ;;
  fi_global) ARGS+=(--attention-config '{"backend_per_kind":{"full_attention":"FLASHINFER","sliding_window":"FLASH_ATTN"}}') ;;
  *) echo "ATTN=fa|fi|fi_global"; exit 1 ;;
esac
EXTRA_MOUNTS=()
case "${SPEC:-none}" in
  none) ;;
  dflash2)
    case "${DRAFT_SAMPLE:-greedy}" in  # the two options only make sense together
      greedy) DRAFT_OPTS= ;;
      block) DRAFT_OPTS=',"draft_sample_method":"probabilistic","rejection_sample_method":"block"' ;;
      *) echo "DRAFT_SAMPLE=greedy|block"; exit 1 ;;
    esac
    # vLLM picks the DFlash speculator only when the drafter path contains "dflash"
    EXTRA_MOUNTS=(-v "${DRAFT_DIR:-$HOME/data/models/muse-glimmer-1.5-30b-dflash2-w4a16}:/models/muse-dflash2:ro")
    ARGS+=(--speculative-config "{\"method\":\"dflash\",\"model\":\"/models/muse-dflash2\",\"num_speculative_tokens\":${NSPEC:-15}${SPEC_SCHEDULE:+,\"num_speculative_tokens_per_batch_size\":$SPEC_SCHEDULE}$DRAFT_OPTS}") ;;
  *) echo "SPEC=none|dflash2"; exit 1 ;;
esac
[ -n "${CG_MAX:-}" ] && ARGS+=(--compilation-config "{\"max_cudagraph_capture_size\":$CG_MAX}")
[ -n "${MNBT:-}" ] && ARGS+=(--max-num-batched-tokens "$MNBT")
[ -n "${BLOCK_SIZE:-}" ] && ARGS+=(--block-size "$BLOCK_SIZE")

MOUNTS=(${EXTRA_MOUNTS[@]+"${EXTRA_MOUNTS[@]}"})
declare -A MSRC=(); MORDER=()
OVERLAYS="${OVERLAYS:-}"; OVERLAYS="${OVERLAYS//,/ }"
for o in ${OVERLAYS:-}; do
  [ -d "$HERE/patches/$o" ] || { echo "no overlay patches/$o"; exit 1; }
  while read -r src dst; do
    [ -z "$src" ] || [ "${src:0:1}" = "#" ] && continue
    [ -n "${MSRC[$dst]:-}" ] || MORDER+=("$dst")
    MSRC[$dst]="$HERE/patches/$o/$src"
  done < "$HERE/patches/$o/mounts.txt"
  [ -f "$HERE/patches/$o/env" ] && while read -r kv; do [ -n "$kv" ] && [ "${kv:0:1}" != "#" ] && MOUNTS+=(-e "$kv"); done < "$HERE/patches/$o/env"
done
for dst in ${MORDER[@]+"${MORDER[@]}"}; do MOUNTS+=(-v "${MSRC[$dst]}:$dst:ro"); done

VLLM_EXTRA=${VLLM_EXTRA:-}; EXTRA_ENV=${EXTRA_ENV:-}
CMD=(docker run -d --name "$NAME" --gpus "\"device=$GPUS\"" --ipc=host --shm-size 16g -p "127.0.0.1:$PORT:8000"
     -e NCCL_P2P_DISABLE=1 -e NCCL_CUMEM_ENABLE=0 -e VLLM_USE_RUST_FRONTEND=${RUST_FE:-0} -e TRITON_CACHE_DIR=/root/.cache/triton
     -v "$CACHE_DIR":/root/.cache -v "$MODEL_DIR":/models/model:ro
     ${MOUNTS[@]+"${MOUNTS[@]}"} ${EXTRA_ENV//,/ }
     "$IMAGE" /models/model "${ARGS[@]}" ${VLLM_EXTRA//,/ } "$@")
if [ "${DRY_RUN:-0}" = 1 ]; then printf '%q ' "${CMD[@]}"; echo; exit 0; fi

[ -f "$MODEL_DIR/model.safetensors.index.json" ] || { echo "no model in $MODEL_DIR"; exit 1; }
if [ "${FORCE:-0}" != 1 ]; then
  for g in ${GPUS//,/ }; do
    used=$(nvidia-smi -i "$g" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
    [ "${used:-0}" -gt 500 ] && { echo "GPU$g busy (${used} MiB); free it or FORCE=1"; exit 1; }
  done
fi
# one server from this image at a time (Qwen4 shares it; two servers exhausted host RAM on 2026-12-04)
others=$(docker ps --filter "ancestor=$IMAGE" --format '{{.Names}}' | grep -vx "$NAME" || true)
[ -z "$others" ] || { echo "another server from this image is running ($others); stop it first"; exit 1; }
avail_gib=$(( $(awk '/^MemAvailable:/ {print $2}' /proc/meminfo) / 1048576 ))
[ "$avail_gib" -ge "${MIN_HOST_GIB:-24}" ] || { echo "only ${avail_gib} GiB host RAM available (MIN_HOST_GIB=${MIN_HOST_GIB:-24})"; exit 1; }
docker rm -f "$NAME" >/dev/null 2>&1 || true
mkdir -p "$HERE/logs"
printf '%q ' "${CMD[@]}" > "$HERE/logs/$NAME.last_cmd.txt"; echo >> "$HERE/logs/$NAME.last_cmd.txt"
"${CMD[@]}"
echo "started $NAME on 127.0.0.1:$PORT (SPEC=${SPEC:-none} KV=${KV:-auto} OVERLAYS='${OVERLAYS:-}'); docker logs -f $NAME"
