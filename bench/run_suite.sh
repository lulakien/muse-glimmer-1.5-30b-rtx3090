#!/usr/bin/env bash
# Full benchmark suite: telemetry + every script + markdown summary.
#
#   ./run_suite.sh LABEL
#
# Results -> $RESULTS_ROOT/$LABEL/ (default <project>/results/$LABEL/).
# Env knobs (defaults are the real benchmark):
#   BASE, MODEL, CONTEXTS=short,16k,64k,131k, NEEDLES=16000,64000,128000
#   DECODE_TOKENS=512 DECODE_REPS=3 DECODE_C4_REPS=1 DECODE_WARMUP=1
#   AGENT_MAX_TOKENS=256 AGENT_REPS=0 AGENT_WARMUP=1 AGENT_SAMPLED=0
#   NEEDLE_REPS=1 NEEDLE_MAX_TOKENS=256 GREEDY_N=256 TELEMETRY_INTERVAL=1
set -u

LABEL=${1:-}
if [ -z "$LABEL" ]; then
    echo "usage: $0 LABEL" >&2
    exit 2
fi

HERE=$(cd "$(dirname "$0")" && pwd)
PROJECT=$(cd "$HERE/.." && pwd)
RESULTS_ROOT=${RESULTS_ROOT:-$PROJECT/results}
OUT=${OUT:-$RESULTS_ROOT/$LABEL}
PY=${PYTHON:-python3}
mkdir -p "$OUT"
LOG="$OUT/suite.log"
: > "$LOG"

CONTEXTS=${CONTEXTS:-short,16k,64k,131k}
NEEDLES=${NEEDLES:-16000,64000,128000}
DECODE_TOKENS=${DECODE_TOKENS:-512}
DECODE_REPS=${DECODE_REPS:-3}
DECODE_C4_REPS=${DECODE_C4_REPS:-1}
DECODE_WARMUP=${DECODE_WARMUP:-1}
AGENT_MAX_TOKENS=${AGENT_MAX_TOKENS:-256}
AGENT_REPS=${AGENT_REPS:-0}
AGENT_WARMUP=${AGENT_WARMUP:-1}
AGENT_SAMPLED=${AGENT_SAMPLED:-0}
NEEDLE_REPS=${NEEDLE_REPS:-1}
NEEDLE_MAX_TOKENS=${NEEDLE_MAX_TOKENS:-1024}
GREEDY_N=${GREEDY_N:-256}
TELEMETRY_INTERVAL=${TELEMETRY_INTERVAL:-1}

{
    echo "label: $LABEL"
    echo "date: $(date -Is)"
    echo "base: ${BASE:-http://127.0.0.1:8030 (default)}"
    echo "model: ${MODEL:-muse-glimmer-1.5-30b (default)}"
    echo "contexts: $CONTEXTS"
    echo "needles: $NEEDLES"
    echo "decode_tokens: $DECODE_TOKENS"
} > "$OUT/command.txt"

TEL_PID=""
cleanup_telemetry() {
    if [ -n "$TEL_PID" ]; then
        kill -TERM "$TEL_PID" 2>/dev/null || true
        wait "$TEL_PID" 2>/dev/null || true
        TEL_PID=""
    fi
}
cleanup() { cleanup_telemetry; }
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

rm -f "$OUT/telemetry.csv"
"$PY" "$HERE/telemetry.py" --out "$OUT/telemetry.csv" \
    --interval "$TELEMETRY_INTERVAL" > "$OUT/telemetry.log" 2>&1 &
TEL_PID=$!
sleep 0.3

FAIL=0
run() {
    local name=$1
    shift
    echo "=== $name ===" | tee -a "$LOG"
    if "$@" >> "$LOG" 2>&1; then
        echo "ok   $name"
    else
        echo "FAIL $name"
        FAIL=1
    fi
}

run decode_ab "$PY" "$HERE/decode_ab.py" --label "$LABEL" \
    --tokens "$DECODE_TOKENS" --reps "$DECODE_REPS" \
    --c4-reps "$DECODE_C4_REPS" --warmup "$DECODE_WARMUP" \
    --out "$OUT/decode_ab.json"

AGENT_ARGS=(--contexts "$CONTEXTS" --max-tokens "$AGENT_MAX_TOKENS"
            --reps "$AGENT_REPS" --warmup "$AGENT_WARMUP"
            --label "$LABEL" --out "$OUT/agent_stream.json")
if [ "$AGENT_SAMPLED" != "0" ]; then
    AGENT_ARGS+=(--sampled)
fi
run agent_stream "$PY" "$HERE/agent_stream.py" "${AGENT_ARGS[@]}"

run toolcall_parity "$PY" "$HERE/toolcall_parity.py" \
    --out "$OUT/toolcall_parity.json"

run needle "$PY" "$HERE/needle.py" --lengths "$NEEDLES" \
    --reps "$NEEDLE_REPS" --max-tokens "$NEEDLE_MAX_TOKENS" \
    --out "$OUT/needle.json"

BASELINE="$RESULTS_ROOT/greedy_ref_baseline.json"
if [ -f "$BASELINE" ]; then
    run greedy_compare "$PY" "$HERE/greedy_ref.py" compare \
        --ref "$BASELINE" --n "$GREEDY_N" --out "$OUT/greedy_ref_compare.json"
else
    run greedy_record "$PY" "$HERE/greedy_ref.py" record \
        --n "$GREEDY_N" --out "$BASELINE"
    if [ -f "$BASELINE" ]; then
        cp "$BASELINE" "$OUT/greedy_ref_baseline.json"
    fi
fi

run nll "$PY" "$HERE/nll.py" --out "$OUT/nll.json"

cleanup_telemetry
run summary "$PY" "$HERE/summarize.py" "$OUT" --out "$OUT/summary.md"

echo "results: $OUT (failures: $FAIL)"
exit "$FAIL"
