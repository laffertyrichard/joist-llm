#!/usr/bin/env bash
# Launch the three MLX servers used by opencode (planner + two executors).
# All servers are routed through benchmarks/_mlx_server_no_mpi.py because the
# system MPICH install crashes mlx_lm.server's distributed-init probe.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WRAPPER="${REPO_ROOT}/benchmarks/_mlx_server_no_mpi.py"
PYTHON="${HOME}/.local/share/uv/tools/mlx-lm/bin/python"

LOG_DIR="${HOME}/.local/state/mlx-servers"
PID_FILE="${LOG_DIR}/pids"

mkdir -p "${LOG_DIR}"
: > "${PID_FILE}"

if [[ ! -x "${PYTHON}" ]]; then
  echo "mlx-lm tool python not found at ${PYTHON} — install with: uv tool install mlx-lm" >&2
  exit 1
fi
if [[ ! -f "${WRAPPER}" ]]; then
  echo "MLX server wrapper missing at ${WRAPPER}" >&2
  exit 1
fi

start() {
  local name="$1" model="$2" port="$3"
  local log="${LOG_DIR}/${name}.log"
  if lsof -iTCP:"${port}" -sTCP:LISTEN -n -P >/dev/null 2>&1; then
    echo "port ${port} already in use — skipping ${name}" >&2
    return
  fi
  echo "starting ${name}  model=${model}  port=${port}  log=${log}"
  nohup "${PYTHON}" "${WRAPPER}" \
    --model "${model}" \
    --port "${port}" \
    --host 127.0.0.1 \
    --log-level WARNING \
    >"${log}" 2>&1 &
  local pid=$!
  printf '%s %s %s\n' "${name}" "${pid}" "${port}" >> "${PID_FILE}"
}

start planner mlx-community/Qwen3-32B-4bit                       7001
start coder   mlx-community/Qwen2.5-Coder-32B-Instruct-4bit      7002
start fast    mlx-community/Qwen3-30B-A3B-Instruct-2507-4bit     7003

echo
echo "PIDs ($(wc -l <"${PID_FILE}" | tr -d ' ') started):"
cat "${PID_FILE}"
echo
echo "Health-check (each may take 30-60s to load weights):"
echo "  curl -s http://127.0.0.1:7001/v1/models | jq ."
echo "  curl -s http://127.0.0.1:7002/v1/models | jq ."
echo "  curl -s http://127.0.0.1:7003/v1/models | jq ."
echo
echo "Stop everything: scripts/mlx_servers_stop.sh"
