# joist-llm

FastAPI service that backs **Joist**, a construction cost-estimation platform, with a
pluggable LLM layer. Swap between local models (Ollama, MLX) and cloud APIs
(Anthropic, OpenAI, Z.ai) without touching endpoint code. Includes a RAG retriever over
construction reference data and a benchmark suite for picking models.

## Endpoints

| Method | Path | Purpose |
|--------|------|---------|
| `POST` | `/parse` | Extract structured data from a document (e.g. a bid PDF) |
| `POST` | `/query` | Natural-language question, grounded with RAG retrieval |
| `POST` | `/chat` | Conversational estimation assistant (streaming supported) |
| `POST` | `/transform` | Reshape/normalize structured estimation data |
| `GET`  | `/health` | Liveness check |

## Quick start

```bash
pip install -e ".[dev]"           # add ,rag ,benchmark ,domain as needed
uvicorn joist_llm.main:app --port 8100
curl localhost:8100/health
```

Or with Docker (uses a host Ollama by default):

```bash
docker compose up --build
```

## Configuration

All settings are env vars prefixed `JOIST_LLM_` (see `src/joist_llm/config.py`).

```bash
JOIST_LLM_PROVIDER=ollama          # ollama | openai | anthropic | zai | mlx
JOIST_LLM_LARGE_MODEL=mistral-small:24b
JOIST_LLM_SMALL_MODEL=qwen2.5:7b
JOIST_LLM_VISION_MODEL=gemma3:12b
JOIST_LLM_CODING_MODEL=mlx-community/Qwen3.6-35B-A3B-4bit
JOIST_LLM_MAX_OUTPUT_TOKENS=8192   # raise from MLX's ~512 default to avoid truncated JSON
```

Configuration precedence is explicit: shell environment, repository `.env`, then
application defaults.

Cloud providers also need the matching key: `JOIST_LLM_ANTHROPIC_API_KEY`,
`JOIST_LLM_OPENAI_API_KEY`, or `JOIST_LLM_ZAI_API_KEY`.

The router (`src/joist_llm/routing.py`) picks large/small/vision models per request.

## Local MLX

```bash
MLX_START_CHAT=1 scripts/mlx_servers.sh  # launch Qwen3.6 on port 7004
JOIST_LLM_PROVIDER=mlx JOIST_LLM_MLX_BASE_URL=http://127.0.0.1:7004/v1 \
  uvicorn joist_llm.main:app --port 8100
scripts/mlx_servers_stop.sh
```

## Layout

```
src/joist_llm/
  endpoints/   parse, query, chat, transform handlers
  providers/   ollama, openai, anthropic backends (base.py = interface)
  rag/         embed, index, retrieval over construction reference data
  domain/      catalog, sub-bids, unit handling
  eval/        scoring + dataset helpers
benchmarks/    model benchmark runners (OCR, reasoning, bid extraction)
scripts/       DB/index build, MLX server lifecycle
docs/          findings, milestones, benchmark write-ups
```

## Cleanup agent workspace

The first agentic vertical slice is available at `http://localhost:8100/workspace`.
It inspects a Git repository and the configured Hugging Face/MLX cache, emits a
structured cleanup plan, and stops for approval of the exact manifest digest before
any removal. Approved actions are fingerprint-checked again, executed by exact path,
and followed by repository/model verification.

```bash
uvicorn joist_llm.main:app --port 8100
open http://localhost:8100/workspace
```

Runtime state is stored under `~/.local/state/joist/sessions` by default. Override the
state/cache locations with `JOIST_LLM_AGENT_STATE_PATH` and
`JOIST_LLM_HF_CACHE_PATH`. See `docs/agent-cleanup-mvp-design.md` for safety and module
boundaries.

## Coding agent workspace — Phase 2 UAT

Phase 2 uses one explicit serving tuple and never falls back to Ollama or another model:
`mlx` + `http://127.0.0.1:7004/v1` +
`mlx-community/Qwen3.6-35B-A3B-4bit`. Settings precedence is shell environment, the
repository `.env`, then application defaults. A Joist process must be fully restarted after
configuration changes because settings, provider, router, and runtime objects are cached.

**Terminal 1 — start the MLX chat server and wait for the exact model:**

```bash
cd /path/to/joist-llm
scripts/mlx_servers_stop.sh || true
MLX_START_CHAT=1 scripts/mlx_servers.sh

until body="$(curl -fsS http://127.0.0.1:7004/v1/models)" && \
  printf '%s' "$body" | uv run python -c \
  'import json,sys; expected="mlx-community/Qwen3.6-35B-A3B-4bit"; ids={item["id"] for item in json.load(sys.stdin)["data"]}; assert expected in ids, sorted(ids); print("MLX ready:", expected)'
do
  echo "Waiting for MLX on port 7004..."
  sleep 2
done
```

**Terminal 2 — create isolated disposable state and start a fresh Joist process:**

```bash
cd /path/to/joist-llm
test -f .env

UAT_BASE="${TMPDIR:-/tmp}"
UAT_BASE="${UAT_BASE%/}"
export JOIST_LLM_UAT_ROOT="$(mktemp -d "$UAT_BASE/joist-llm-uat.XXXXXX")"
export JOIST_LLM_AGENT_STATE_PATH="$JOIST_LLM_UAT_ROOT/sessions"
export JOIST_LLM_HF_CACHE_PATH="$JOIST_LLM_UAT_ROOT/hf-cache"
mkdir -p -- "$JOIST_LLM_AGENT_STATE_PATH" "$JOIST_LLM_HF_CACHE_PATH"
printf 'Isolated UAT data: %s\n' "$JOIST_LLM_UAT_ROOT"

export JOIST_LLM_UAT_WORKSPACE="/private/tmp/joist-phase2-uat"
test -d "$JOIST_LLM_UAT_WORKSPACE/.git"
export JOIST_LLM_AGENT_WORKSPACE_ROOTS="$JOIST_LLM_UAT_WORKSPACE"
export JOIST_LLM_AGENT_APPROVAL_TOKEN="$(uv run python -c 'import secrets; print(secrets.token_urlsafe(32))')"
printf '%s' "$JOIST_LLM_AGENT_APPROVAL_TOKEN" | pbcopy

uv run uvicorn joist_llm.main:app --host 127.0.0.1 --port 8100
```

Keep this terminal and its printed `JOIST_LLM_UAT_ROOT` for the entire run. For an
interrupted-session restart, reuse the same exported paths and do **not** recreate or remove
the directory. The empty isolated Hugging Face cache also keeps Cleanup smoke tests away
from the real user cache. Coding edits remain confined separately by the disposable
`JOIST_LLM_UAT_WORKSPACE` allowlist.

Startup stops with a configuration error unless port 7004 is reachable, `/v1/models`
succeeds, and the server advertises the exact configured coding model.

**Terminal 3 — confirm the tuple resolved and preflighted:**

```bash
curl -fsS http://127.0.0.1:8100/health/configuration | \
  uv run python -c 'import json,sys; d=json.load(sys.stdin); expected={"provider":"mlx","base_url":"http://127.0.0.1:7004/v1","coding_model":"mlx-community/Qwen3.6-35B-A3B-4bit","startup_preflight":"passed"}; assert all(d.get(k)==v for k,v in expected.items()), d; print(json.dumps(d, indent=2))'
open http://127.0.0.1:8100/workspace
```

Paste the approval token from the clipboard, select Coding, and submit the UAT task. Joist
rechecks MLX readiness before creating the session. Confirm the returned session reports
`active_model_id` as `mlx-community/Qwen3.6-35B-A3B-4bit` and stops at
`AWAITING_APPROVAL`; inspect the exact paths, proposed diff, and validation argv before
approving anything.

**After UAT — inspect and remove only the disposable state:**

```bash
find "$JOIST_LLM_UAT_ROOT" -maxdepth 3 -type f -print
case "$JOIST_LLM_UAT_ROOT" in
  "$UAT_BASE"/joist-llm-uat.*) rm -rf -- "$JOIST_LLM_UAT_ROOT" ;;
  *) printf 'Refusing unexpected cleanup path: %s\n' "$JOIST_LLM_UAT_ROOT" >&2; false ;;
esac
unset JOIST_LLM_UAT_ROOT JOIST_LLM_AGENT_STATE_PATH JOIST_LLM_HF_CACHE_PATH
unset JOIST_LLM_UAT_WORKSPACE JOIST_LLM_AGENT_WORKSPACE_ROOTS JOIST_LLM_AGENT_APPROVAL_TOKEN
```

Joist inspects relevant tracked source/tests, creates an immutable file-level plan, waits
for plan-digest approval, applies structured edits only to approved paths, runs exact
approved validation commands, performs at most three correction cycles, reviews the diff,
and reruns final verification. Coding routes fail closed when no approval token is
configured, default the workspace allowlist to the launch directory, and reject roots
outside `JOIST_LLM_AGENT_WORKSPACE_ROOTS`. See `docs/agent-coding-phase2-design.md`.

## Tests

```bash
pytest                  # browser regression skips unless explicitly enabled
pytest -m "not slow"    # skip model-download / hardware integration tests
JOIST_BROWSER_TESTS=1 uv run pytest -q tests/browser/test_approval_controls.py
ruff check . && ruff format .
```

The browser regression uses the locally installed `agent-browser` package through
`npx --no-install`; it never downloads browser tooling during the test.
