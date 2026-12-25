#!/usr/bin/env bash
# One idle GPU, no server running. Hold the GPU lock: flock /tmp/qwen4-gpu.lock patches/tiles/run_sweep.sh ...
#   GPU=0 run_sweep.sh search --shapes 19968x6656,4352x6656 --out /out/a.json     ~6 min per shape on the first run
#   run_sweep.sh search --pick /out/muse_tiles.json /out/a.json ...               winners (OUT [results/tiles] = /out)
#   GPU=0 run_sweep.sh verify        checks muse_tiles.json through the overlay's code path
# Per-GPU shapes (N x K) with mgfuse. 2 GPUs: gate_up 19968x6656, down 6656x9984, o 6656x2048, q/k/v/gate 4352x6656.
# 1 GPU: 39936x6656, 6656x19968, 6656x4096, 8704x6656.   JOBS [4] compile threads
set -euo pipefail
D=$(cd "$(dirname "$0")" && pwd); REPO=$(cd "$D/../.." && pwd)
source "$REPO/launch/image.env"
GPU=${GPU:-0}; MODE=${1:?search or verify}; shift
OUT=${OUT:-$REPO/results/tiles}; CACHE=${CACHE:-$HOME/.cache/muse-tiles}; mkdir -p "$OUT" "$CACHE"
case "$MODE" in search) A=() ;; verify) A=(--verify /s/muse_tiles.json) ;; *) echo "search|verify"; exit 1 ;; esac
exec docker run --rm --name "muse-tiles-$GPU" --gpus "\"device=$GPU\"" --ipc=host \
  -v "$D":/s:ro -v "$OUT":/out -v "$CACHE":/root/.cache -e PYTHONUNBUFFERED=1 -e PYTHONDONTWRITEBYTECODE=1 \
  -e HUMMING_CACHE_DIR=/root/.cache/humming -e HUMMING_TMP_DIR="/root/.cache/humming-tmp-$GPU" \
  -e HUMMING_MAX_PARALLEL_BUILD_WORKERS="${JOBS:-4}" --entrypoint nice "$IMAGE" -n 10 python3 /s/sweep.py ${A[@]+"${A[@]}"} "$@"
