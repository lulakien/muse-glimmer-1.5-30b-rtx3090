#!/usr/bin/env bash
# Distribution test of sampdraft on ONE GPU inside the pinned image (draftopt's speculator file, ~1.5 GB VRAM).
# usage: flock /tmp/qwen4-gpu.lock patches/sampdraft/run_test.sh [requests per case, default 1000000]     GPU [0]
set -euo pipefail
HERE=$(cd "$(dirname "$0")/../.." && pwd)
source "$HERE/launch/image.env"
SP=/usr/local/lib/python3.14/dist-packages
exec nice docker run --rm --name sampdraft-test --gpus "\"device=${GPU:-0}\"" \
  -v "$HERE/patches/sampdraft":/t:ro -e PYTHONUNBUFFERED=1 -e PYTHONDONTWRITEBYTECODE=1 \
  -v "$HERE/patches/draftopt/dflash2_speculator.py:$SP/vllm/v1/worker/gpu/spec_decode/dflash2/speculator.py:ro" \
  -v "$HERE/patches/draftopt/qwen3_dflash2.py:$SP/vllm/model_executor/models/qwen3_dflash2.py:ro" \
  -v "$HERE/patches/sampdraft/rejection_sampler_utils.py:$SP/vllm/v1/worker/gpu/spec_decode/rejection_sampler_utils.py:ro" \
  --entrypoint python3 "$IMAGE" /t/test_exact.py "${1:-1000000}"
