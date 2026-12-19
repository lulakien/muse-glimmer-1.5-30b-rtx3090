#!/usr/bin/env bash
# Profile decode at long context: warm the prefix cache with a ~CTX-token code prompt, then profile a second request
# that reuses it (decode only). usage: scripts/prof_longdecode.sh LABEL CTX "ENV=..." [PROFILE]
set -eu
cd "$(dirname "$0")/.."
label=$1; ctx=$2; envs=$3; prof=${4:-serve}
CD=${CACHE_DIR:-$HOME/.cache/muse-glimmer}
docker run --rm -v "$CD":/c alpine rm -rf /c/prof_tmp
launch/stop.sh >/dev/null 2>&1 || true
env FORCE=1 $envs VLLM_EXTRA=${VLLM_EXTRA:+$VLLM_EXTRA,}--profiler-config.profiler=torch,--profiler-config.torch_profiler_dir=/root/.cache/prof_tmp launch/$prof.sh > /dev/null
for i in $(seq 1 150); do curl -sf localhost:8030/v1/models >/dev/null && break; sleep 5; done
CTX=$ctx python3 - <<'PY'
import json, os, sys, urllib.request, time
B="http://127.0.0.1:8030"
def post(path, body=None, t=900):
    r = urllib.request.Request(B+path, data=json.dumps(body or {}).encode(), headers={"Content-Type":"application/json"})
    return json.loads(urllib.request.urlopen(r, timeout=t).read() or b"{}")
m = "muse-glimmer-1.5-30b"
src = open("bench/common.py").read() + open("bench/agent_stream.py").read()
n1 = len(post("/tokenize", {"model": m, "prompt": src})["tokens"])
text = src * (int(os.environ["CTX"]) // n1 + 1)
ids = post("/tokenize", {"model": m, "prompt": text})["tokens"][: int(os.environ["CTX"])]
prompt = post("/detokenize", {"model": m, "tokens": ids})["prompt"] + "\n\n# Now write a function that parses the above JSON results:\ndef"
body = lambda: {"model": m, "prompt": prompt, "max_tokens": 128, "min_tokens": 128, "ignore_eos": True, "temperature": 0}
if os.environ.get("PROF_PREFILL"):
    post("/v1/completions", {"model": m, "prompt": "warm up " * 600, "max_tokens": 4})
    post("/start_profile"); t = time.time(); post("/v1/completions", body() | {"max_tokens": 1, "min_tokens": 1})
    print(f"profiled cold prefill {time.time()-t:.2f}s"); post("/stop_profile"); sys.exit(0)
t = time.time(); post("/v1/completions", body()); print(f"warm (prefill) {time.time()-t:.1f}s", flush=True)
post("/start_profile"); t = time.time(); r = post("/v1/completions", body()); dt = time.time() - t; post("/stop_profile")
print(f"profiled request {dt:.2f}s -> {127/dt:.1f} tok/s incl. ttft")
PY
sleep 25
launch/stop.sh >/dev/null 2>&1 || true
f=$(ls -t "$CD"/prof_tmp/*rank0*.json.gz "$CD"/prof_tmp/*/*rank0*.json.gz 2>/dev/null | head -1)
cp "$f" "results/profile/longdec_${label}_rank0.json.gz"
python3 scripts/trace_summary.py "results/profile/longdec_${label}_rank0.json.gz" > "results/profile/longdec_${label}_rank0.md"
