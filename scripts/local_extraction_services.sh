#!/usr/bin/env bash
# Launch the two host-side services the Joist pilot calls:
#   - olmOCR sidecar (FastAPI) on OLMOCR_PORT
#   - local LLM (mlx_lm.server via the no-MPI wrapper) on LLM_PORT
# Both bind 127.0.0.1; Docker reaches them via host.docker.internal.
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OLMOCR_PORT="${OLMOCR_PORT:-7200}"
LLM_PORT="${LLM_PORT:-7100}"
LLM_MODEL="${LOCAL_LLM_MODEL:-mlx-community/Qwen3-30B-A3B-Instruct-2507-4bit}"
MLX_LM_PY="${HOME}/.local/share/uv/tools/mlx-lm/bin/python"
# The sidecar host process needs the OCR render + web deps (pypdfium2, PIL, fastapi,
# uvicorn) and the editable joist_llm install — i.e. the MAIN repo env, NOT the mlx-vlm
# tool env (which lacks pypdfium2). transcribe_doc spawns the mlx-vlm vision worker as a
# subprocess (via MLX_VLM_PYTHON) on its own, so the host process doesn't import mlx-vlm.
SIDECAR_PY="${SIDECAR_PY:-python3}"
LOG_DIR="${HOME}/.local/state/joist-local"; mkdir -p "$LOG_DIR"

echo "starting olmOCR sidecar on :${OLMOCR_PORT}"
nohup "$SIDECAR_PY" -m uvicorn scripts.olmocr_sidecar:app \
  --host 127.0.0.1 --port "$OLMOCR_PORT" --app-dir "$REPO" \
  >"$LOG_DIR/olmocr.log" 2>&1 &

echo "starting LLM server (${LLM_MODEL}) on :${LLM_PORT}"
nohup "$MLX_LM_PY" "$REPO/benchmarks/_mlx_server_no_mpi.py" \
  --model "$LLM_MODEL" --port "$LLM_PORT" --host 127.0.0.1 \
  --trust-remote-code --log-level WARNING \
  >"$LOG_DIR/llm.log" 2>&1 &

echo "waiting for readiness..."
for url in "http://127.0.0.1:${OLMOCR_PORT}/health" "http://127.0.0.1:${LLM_PORT}/v1/models"; do
  for i in $(seq 1 100); do curl -sf "$url" >/dev/null 2>&1 && { echo "ready: $url"; break; }; sleep 3; done
done
echo "done. logs in $LOG_DIR"
