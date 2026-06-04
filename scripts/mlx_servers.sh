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
  # --trust-remote-code is required by custom-arch models (e.g. Kimi-Linear) and is
  # harmless for the others. Harmless globally; do not remove unless dropping Kimi.
  nohup "${PYTHON}" "${WRAPPER}" \
    --model "${model}" \
    --port "${port}" \
    --host 127.0.0.1 \
    --trust-remote-code \
    --log-level WARNING \
    >"${log}" 2>&1 &
  local pid=$!
  printf '%s %s %s\n' "${name}" "${pid}" "${port}" >> "${PID_FILE}"
}

# MEMORY BUDGET (64GB, Metal OOMs ~61GB resident): keep at most TWO warm servers.
# Kimi-48B coder (26G) + Qwen3-2507 (16G) = ~42G is safe. Adding the dense Qwen3-32B
# planner (17G) → 59G → OOM. So the planner role is served by the SAME Qwen3-2507 server
# (port 7003); opencode's planner + fast agents both point there. See
# docs/local-agent-toolcall-sweep-2026-05-29.md.
#
# Chat brain for joist-llm's RAG-grounded /chat endpoint (Qwen3.6-35B-A3B, ~19G).
# MEMORY (64G, ~61G OOM ceiling): the chat server CANNOT run additively on top of both
# executors — Kimi-48B 26G + Qwen3-2507 16G = 42G; +19G = 61G → OOM. So MLX_START_CHAT=1
# starts the chat brain IN PLACE OF the Kimi coder, keeping the 2507 fast executor:
# chat 19G + 2507 16G ≈ 35G, safe. Default (flag unset) is the opencode coder+fast pair.
#   MLX_START_CHAT=1 scripts/mlx_servers.sh   # serve joist-llm /chat
#   scripts/mlx_servers.sh                    # opencode executors (no chat brain)
#
# Kimi-Linear is the only local model that reliably emits whole-file Write tool calls
# (was Qwen2.5-Coder-32B: slow + could not emit tool calls reliably).
if [[ "${MLX_START_CHAT:-0}" == "1" ]]; then
  start chat         mlx-community/Qwen3.6-35B-A3B-4bit              7004
else
  start coder        mlx-community/Kimi-Linear-48B-A3B-Instruct-4bit    7002
fi
start planner-fast mlx-community/Qwen3-30B-A3B-Instruct-2507-4bit     7003

# To use the dense Qwen3-32B planner instead, free memory first: run a single coder
# server, OR drop --model preload. Do NOT start it alongside Kimi + 2507 (OOM).
# start planner mlx-community/Qwen3-32B-4bit 7001

echo
echo "PIDs ($(wc -l <"${PID_FILE}" | tr -d ' ') started):"
cat "${PID_FILE}"
echo
echo "Health-check (each may take 30-60s to load weights):"
while read -r _name _pid port; do
  echo "  curl -s http://127.0.0.1:${port}/v1/models | jq ."
done <"${PID_FILE}"
echo
echo "Stop everything: scripts/mlx_servers_stop.sh"
