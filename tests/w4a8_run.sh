#!/usr/bin/env bash
# Run a python command on ONE GPU inside the pinned vLLM image (caller wraps this in flock /tmp/qwen4-gpu.lock).
# usage: tests/w4a8_run.sh [GPU=0] "python3 tests/xyz.py args; python3 ..."
set -euo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd)
source "$HERE/launch/image.env"
GPU=${GPU:-0}
docker rm -f w4a8-bench >/dev/null 2>&1 || true
OV=()  # the w4a8 overlay's humming files (config field + patched loaders), not its vLLM file
while read -r src dst; do
  case "$src" in humming_config.py|*.cuh|muse_w4a8.py) OV+=(-v "$HERE/patches/w4a8/$src:$dst:ro") ;; esac
done < "$HERE/patches/w4a8/mounts.txt"
exec nice -n 5 docker run --rm --name w4a8-bench --gpus "\"device=$GPU\"" --ipc=host \
  -v "$HERE":/w -v "$HOME/.cache/muse-w4a8":/root/.cache \
  -v "$HOME/data/models/muse-glimmer-1.5-30b-int4":/int4:ro "${OV[@]}" \
  -e HUMMING_CACHE_DIR=/root/.cache/humming -e HUMMING_TMP_DIR=/root/.cache/humming-tmp \
  -e TRITON_CACHE_DIR=/root/.cache/triton -e PYTHONUNBUFFERED=1 -w /w \
  --entrypoint bash "$IMAGE" -c "$1"
