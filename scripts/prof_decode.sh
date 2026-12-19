#!/usr/bin/env bash
# Profile single-stream greedy decode (decode_ab's prose or code prompt, 128 forced tokens) with the torch profiler.
# usage: scripts/prof_decode.sh LABEL prose|code "ENV=... ENV=..."   (take /tmp/qwen4-gpu.lock around it)
# Trace -> results/profile/decode_<LABEL>_rank0.json.gz, summary -> .md (scripts/trace_summary.py).
set -eu
cd "$(dirname "$0")/.."
label=$1; kind=$2; envs=$3
CD=${CACHE_DIR:-$HOME/.cache/muse-glimmer}
docker run --rm -v "$CD":/c alpine rm -rf /c/prof_tmp
launch/stop.sh >/dev/null 2>&1 || true
env FORCE=1 $envs VLLM_EXTRA=${VLLM_EXTRA:+$VLLM_EXTRA,}--profiler-config.profiler=torch,--profiler-config.torch_profiler_dir=/root/.cache/prof_tmp launch/serve.sh > /dev/null
for i in $(seq 1 120); do curl -sf localhost:8030/v1/models >/dev/null && break; sleep 5; done
KIND=$kind python3 - <<'PY'
import json, os, sys, urllib.request
sys.path.insert(0, "bench")
import decode_ab as D
p = D.PROMPTS[os.environ["KIND"]]
def post(path, body=None):
    r = urllib.request.Request("http://127.0.0.1:8030"+path, data=json.dumps(body or {}).encode(), headers={"Content-Type":"application/json"})
    return urllib.request.urlopen(r, timeout=600).read()
m = json.loads(urllib.request.urlopen("http://127.0.0.1:8030/v1/models").read())["data"][0]["id"]
body = lambda n: {"model": m, "messages": [{"role": "user", "content": f"[{n}] " + p}], "max_tokens": 128,
                  "min_tokens": 128, "ignore_eos": True, "temperature": 0,
                  "chat_template_kwargs": {"reasoning_effort": "low"}}
post("/v1/chat/completions", body("warm"))
post("/start_profile")
post("/v1/chat/completions", body("prof"))
post("/stop_profile")
PY
sleep 20
launch/stop.sh >/dev/null 2>&1 || true
f=$(ls -t "$CD"/prof_tmp/*rank0*.json.gz "$CD"/prof_tmp/*/*rank0*.json.gz 2>/dev/null | head -1)
[ -n "$f" ] || { echo "no rank0 trace in $CD/prof_tmp"; ls -R "$CD/prof_tmp" | head; exit 1; }
cp "$f" "results/profile/decode_${label}_rank0.json.gz"
python3 scripts/trace_summary.py "results/profile/decode_${label}_rank0.json.gz" > "results/profile/decode_${label}_rank0.md"
head -3 "results/profile/decode_${label}_rank0.md"
