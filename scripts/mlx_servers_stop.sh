#!/usr/bin/env bash
# Stop the MLX servers launched by mlx_servers.sh.
set -euo pipefail

PID_FILE="${HOME}/.local/state/mlx-servers/pids"

if [[ ! -f "${PID_FILE}" ]]; then
  echo "no pidfile at ${PID_FILE} — nothing to stop"
  exit 0
fi

while read -r name pid port; do
  if kill -0 "${pid}" 2>/dev/null; then
    echo "stopping ${name}  pid=${pid}  port=${port}"
    kill "${pid}" || true
  else
    echo "${name} (pid ${pid}) already gone"
  fi
done < "${PID_FILE}"

rm -f "${PID_FILE}"
