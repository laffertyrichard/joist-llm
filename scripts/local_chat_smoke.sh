#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
CHAT_MODEL=${JOIST_LLM_CHAT_MODEL:-mlx-community/Qwen3.6-35B-A3B-4bit}
MLX_URL=${JOIST_LLM_MLX_BASE_URL:-http://127.0.0.1:7004/v1}
API_URL=${JOIST_LLM_API_URL:-http://127.0.0.1:18090}
RAG_DB=${JOIST_LLM_RAG_DB_PATH:-$REPO_ROOT/training-data/_derived/construction.db}

if [[ "${1:-}" == "--print-launch" ]]; then
  cat <<EOF
PYTHONPATH=src \\
JOIST_LLM_PROVIDER=mlx \\
JOIST_LLM_MLX_BASE_URL=$MLX_URL \\
JOIST_LLM_RAG_DB_PATH=$RAG_DB \\
JOIST_LLM_SMALL_MODEL=$CHAT_MODEL \\
JOIST_LLM_LARGE_MODEL=$CHAT_MODEL \\
uv run --extra rag --extra rag-cloud \\
  python -m uvicorn joist_llm.main:app --host 127.0.0.1 --port ${API_URL##*:}
EOF
  exit 0
fi

test -f "$RAG_DB" || { echo "missing RAG DB: $RAG_DB" >&2; exit 1; }

curl -fsS "$MLX_URL/models" | grep -F "$CHAT_MODEL" >/dev/null || {
  echo "MLX model not available at $MLX_URL: $CHAT_MODEL" >&2
  exit 1
}

curl -fsS "$API_URL/health" >/dev/null || {
  echo "joist-llm API is not healthy at $API_URL" >&2
  echo "Run: scripts/local_chat_smoke.sh --print-launch" >&2
  exit 1
}

curl -fsS "$API_URL/chat" \
  -H 'content-type: application/json' \
  -d '{"messages":[{"role":"user","content":"What cost assumptions do we use for kitchen remodel bids?"}],"temperature":0.3,"stream":false}' \
  | python3 -c 'import json,sys; data=json.load(sys.stdin); assert data.get("content"); print("/chat ok")'

curl -fsS "$API_URL/v1/messages" \
  -H 'content-type: application/json' \
  -d '{"model":"'"$CHAT_MODEL"'","max_tokens":2048,"system":"You are helpful.","messages":[{"role":"user","content":"What cost assumptions do we use for kitchen remodel bids?"}]}' \
  | python3 -c 'import json,sys; data=json.load(sys.stdin); assert data.get("content", [{}])[0].get("text"); print("/v1/messages ok")'
