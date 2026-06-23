# Milestone M1A — Chat smoke handoff: explicit local model + RAG DB path

**Created:** 2026-06-23
**Owner:** _unassigned_
**Status:** Local hardening executed; `/chat` and `/v1/messages` live smoke pass with the preflight script; suite local client tests pass. Full browser/UI suite smoke and Claude fallback smoke still pending.

**One-liner:** Capture the operational findings from the M1 local chat smoke so the main repo can resume from a known-good launch shape: explicitly select Qwen3.6-35B-A3B-4bit, point the isolated smoke worktree at the real `construction.db`, and use the committed smoke preflight instead of hand-copying payloads.

---

## Why this milestone exists

M1 moved the code toward a local-first chat backend, but the first live smoke exposed two important operational facts that are not obvious from the API docs:

1. Swagger's generated `"model": "string"` example is dangerous. If left unchanged, joist-llm forwards `string` to the MLX OpenAI-compatible server, which tries to load Hugging Face repo `string` and fails.
2. Isolated worktrees may not contain `training-data/_derived/construction.db`. The API can be healthy while `/chat` fails with `RAG index unavailable` unless `JOIST_LLM_RAG_DB_PATH` points at the main repo's real DB.

This handoff is the operational bridge between "M1 code exists" and "a human can reliably smoke it locally and then run the suite cutover smoke."

---

## Binding context from live smoke

### Repos / branches

Smoke was run against:

- joist-llm smoke worktree: `/Users/mccully/projects/joist-llm-local-model-swap-wt`
- joist-llm branch: `hermes/local-model-swap`
- joist-llm commit: `84d1397 feat: expose local Anthropic chat facade`
- suite smoke worktree: `/Users/mccully/projects/mccully-construction-suite-local-chat-swap-wt`
- suite branch: `hermes/local-chat-swap`
- suite commit: `2d34d177 feat: gate project chat local backend`

Main repo RAG DB discovered by Spotlight:

```text
/Users/mccully/projects/joist-llm/training-data/_derived/construction.db
```

### Port decision

Planned ports `8000` and `8080` were already occupied by an unrelated suite stack from:

```text
/Users/mccully/projects/mccully-construction-suite
```

The user chose to leave that stack untouched and run the smoke on alternate ports.

Used alternate joist-llm API port:

```text
127.0.0.1:18090
```

MLX chat server was already running on:

```text
127.0.0.1:7004
```

with process command:

```text
/Users/mccully/.local/share/uv/tools/mlx-lm/bin/python \
  /Users/mccully/projects/joist-llm-local-model-swap-wt/benchmarks/_mlx_server_no_mpi.py \
  --model mlx-community/Qwen3.6-35B-A3B-4bit \
  --port 7004 \
  --host 127.0.0.1 \
  --trust-remote-code \
  --log-level WARNING
```

---

## Known-good joist-llm launch command

From the isolated worktree:

```bash
cd /Users/mccully/projects/joist-llm-local-model-swap-wt

PYTHONPATH=src \
JOIST_LLM_PROVIDER=mlx \
JOIST_LLM_MLX_BASE_URL=http://127.0.0.1:7004/v1 \
JOIST_LLM_RAG_DB_PATH=/Users/mccully/projects/joist-llm/training-data/_derived/construction.db \
JOIST_LLM_SMALL_MODEL=mlx-community/Qwen3.6-35B-A3B-4bit \
JOIST_LLM_LARGE_MODEL=mlx-community/Qwen3.6-35B-A3B-4bit \
uv run --extra rag --extra rag-cloud \
  python -m uvicorn joist_llm.main:app --host 127.0.0.1 --port 18090
```

Health check:

```bash
python3 - <<'PY'
import urllib.request
with urllib.request.urlopen('http://127.0.0.1:18090/health', timeout=5) as resp:
    print(resp.status, resp.read().decode())
PY
```

Observed:

```text
200 {"status":"ok"}
```

---

## Smoke payloads that should be used

### `/chat` — preferred default routing payload

Do **not** include Swagger's generated `"model": "string"`.

```json
{
  "messages": [
    {
      "role": "user",
      "content": "What cost assumptions do we use for kitchen remodel bids?"
    }
  ],
  "temperature": 0.3,
  "stream": false
}
```

### `/chat` — explicit model payload

This is the payload that made the local model actually run during the smoke:

```json
{
  "messages": [
    {
      "role": "user",
      "content": "What cost assumptions do we use for kitchen remodel bids?"
    }
  ],
  "model": "mlx-community/Qwen3.6-35B-A3B-4bit",
  "temperature": 0.3,
  "stream": false
}
```

### `/v1/messages` — Anthropic-compatible facade payload

```json
{
  "model": "mlx-community/Qwen3.6-35B-A3B-4bit",
  "max_tokens": 2048,
  "system": "You are helpful.",
  "messages": [
    {
      "role": "user",
      "content": "What cost assumptions do we use for kitchen remodel bids?"
    }
  ]
}
```

---

## Failure modes observed

### 1. Bad Swagger example model

Request used:

```json
"model": "string"
```

Observed response:

```json
{
  "detail": "local chat provider unavailable: Error code: 404 - {'error': '401 Client Error. ... Repository Not Found for url: https://huggingface.co/api/models/string/revision/main ...'}"
}
```

Root cause:

- `ChatRequest.model` overrides `ModelRouter.model_for_task("chat")`.
- `"string"` was forwarded to the MLX server.
- MLX attempted to resolve `string` as a Hugging Face repo.

Required behavior for future smoke:

- Omit `model` to use `JOIST_LLM_SMALL_MODEL`, or set it explicitly to `mlx-community/Qwen3.6-35B-A3B-4bit`.
- Do not leave generated examples untouched in Swagger.

Possible hardening follow-up:

- Validate request model values for `provider=mlx` and reject obvious placeholder values (`string`, empty, unknown) with HTTP 422 before calling MLX.
- Consider populating OpenAPI examples with a real local model id or omitting `model` from the example.

### 2. RAG index unavailable in isolated worktree

Observed response:

```json
{
  "detail": "RAG index unavailable: RAG index not found at training-data/_derived/construction.db"
}
```

Root cause:

- The isolated smoke worktree did not contain `training-data/`.
- `Settings.rag_db_path` defaults to relative `training-data/_derived/construction.db`.
- The real DB lives in the main repo checkout.

Required behavior for future smoke:

- Set `JOIST_LLM_RAG_DB_PATH=/Users/mccully/projects/joist-llm/training-data/_derived/construction.db` when launching from a worktree without training data.

Possible hardening follow-up:

- Add a preflight script or README section that checks the RAG DB path before starting uvicorn.
- Log the resolved absolute RAG DB path at startup.

---

## Executed hardening from the efficiency audit

The Ponytail audit report is preserved at:

```text
/Users/mccully/projects/joist-llm/.hermes/plans/2026-06-23_104943-ponytail-local-llm-efficiency-audit-report.md
```

Executed on 2026-06-23:

- `ChatRequest.model` and `AnthropicMessagesRequest.model` now reject the observed placeholder `"string"` and blank/whitespace-only values before MLX sees them.
- Real model ids are stripped before routing, so copied values with surrounding whitespace still work.
- `scripts/local_chat_smoke.sh` now packages the known-good Qwen3.6 + RAG DB + alternate-port smoke.
- Suite `.env.example` documents the alternate-port pilot value:

```bash
JOIST_LLM_CHAT_URL=http://host.docker.internal:18090/v1
```

Verification from the execution pass:

```text
joist focused validation tests: 4 passed
joist relevant endpoint/facade/schema tests: 28 passed
joist ruff: All checks passed
scripts/local_chat_smoke.sh: /chat ok; /v1/messages ok
suite local-chat tests: 4 passed
suite shared Claude-client tests with --import-mode=importlib: 4 passed
suite ruff: All checks passed
```

Broad `tests/test_endpoints.py` still has environment-sensitive failures from live Ollama/RAG assumptions when run as a whole; the changed local-chat seams passed focused tests.

---

## Current state after this handoff

Confirmed:

- MLX server on `127.0.0.1:7004` can list models.
- joist-llm API on `127.0.0.1:18090` returns `/health` 200.
- The explicit model id `mlx-community/Qwen3.6-35B-A3B-4bit` is required for a manual Swagger payload if `model` is present.
- The main repo RAG DB must be referenced explicitly from the isolated worktree.
- `/chat` passes through the committed smoke script.
- `/v1/messages` passes through the committed smoke script.
- Suite local-chat client tests pass against the local-backend seam.

Not yet confirmed in this handoff:

- Full browser/UI suite smoke on alternate ports.
- Claude fallback after stopping joist-llm.
- Smoke note committed from the smoke worktree.

---

## Resume checklist

The shortest path is now the smoke script from the joist-llm worktree:

```bash
cd /Users/mccully/projects/joist-llm-local-model-swap-wt
scripts/local_chat_smoke.sh --print-launch
scripts/local_chat_smoke.sh
```

Use the manual steps below only when debugging one service at a time.

### 1. Start or verify MLX chat server

```bash
curl -sS http://127.0.0.1:7004/v1/models
```

Expected: JSON list includes:

```text
mlx-community/Qwen3.6-35B-A3B-4bit
```

### 2. Start joist-llm with explicit model + DB path

Use the launch command above.

### 3. Verify `/chat`

Use Swagger at:

```text
http://127.0.0.1:18090/docs
```

or post to:

```text
POST http://127.0.0.1:18090/chat
```

Expected response properties:

- HTTP 200
- non-empty `content`
- `model` is `mlx-community/Qwen3.6-35B-A3B-4bit` or equivalent routed value
- `grounded: true`
- `sources` has one or more entries if the RAG DB is available

### 4. Verify `/v1/messages`

Post to:

```text
POST http://127.0.0.1:18090/v1/messages
```

Expected response properties:

- HTTP 200
- `type: "message"`
- `role: "assistant"`
- `content[0].type: "text"`
- non-empty `content[0].text`
- `stop_reason: "end_turn"`

### 5. Continue suite smoke on alternate ports

Because `8000` and `8080` were occupied, use an override or environment-specific Compose path that publishes the smoke stack on unused host ports.

Recommended host ports:

```text
api-gateway host port: 18088 -> container 80
web app host port: 18089 -> container 8080
```

Keep `JOIST_LLM_CHAT_URL` pointed at the alternate joist-llm API:

```bash
JOIST_LLM_CHAT_URL=http://host.docker.internal:18090/v1
```

### 6. Fallback smoke

Only run a real Claude fallback smoke if `ANTHROPIC_API_KEY` is configured and the test payload is non-sensitive.

Expected fallback evidence:

- suite response is non-empty after stopping joist-llm
- no raw 500
- logs include `local_chat_failed_falling_back_to_claude`

---

## Definition of done for this handoff milestone

- [x] Main repo contains this handoff doc.
- [x] M1 smoke runner or README uses explicit `JOIST_LLM_SMALL_MODEL` / `JOIST_LLM_LARGE_MODEL` for Qwen3.6.
- [x] Smoke instructions never show `"model": "string"` as a usable request.
- [x] Worktree smoke instructions set `JOIST_LLM_RAG_DB_PATH` to the main repo DB if `training-data/` is absent.
- [x] `/chat` and `/v1/messages` are both proven with HTTP 200 after the env fix.
- [ ] Full browser/UI suite local-chat smoke and fallback smoke are completed or blocked with documented reason.

---

## Suggested code/docs follow-ups

1. Add curated OpenAPI examples for `/chat` and `/v1/messages` that either omit `model` or use `mlx-community/Qwen3.6-35B-A3B-4bit`.
2. Add a startup/preflight check that logs the resolved `JOIST_LLM_RAG_DB_PATH` and whether the file exists.
3. Run full browser/UI suite local-chat smoke on alternate ports.
4. Run Claude fallback smoke after stopping joist-llm, only with a configured non-sensitive `ANTHROPIC_API_KEY`.
5. Update the M1 live smoke plan if the browser/UI suite smoke finds another alternate-port step.
