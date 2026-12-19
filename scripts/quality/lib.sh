# sourced by the scripts/quality/*.sh hold scripts (run them inside ONE flock /tmp/qwen4-gpu.lock invocation)
# q_wait PORT NAME [TRIES]: wait until the server answers /v1/models; print the log tail and fail if it died
q_wait() {
  local port=${1:-8030} name=${2:-muse-glimmer} tries=${3:-180}
  for _ in $(seq 1 "$tries"); do
    sleep 5
    curl -sf "localhost:$port/v1/models" >/dev/null && return 0
    docker ps -q -f "name=^${name}\$" | grep -q . || { echo "$name DIED"; docker logs --tail 80 "$name" 2>&1; return 1; }
  done
  echo "$name: timeout"; docker logs --tail 40 "$name" 2>&1; return 1
}
q_mem() { echo "[$(date +%T)] MemAvailable $(( $(awk '/^MemAvailable:/ {print $2}' /proc/meminfo) / 1048576 )) GiB; GPU $(nvidia-smi --query-gpu=memory.used --format=csv,noheader | tr '\n' ' ')"; }
