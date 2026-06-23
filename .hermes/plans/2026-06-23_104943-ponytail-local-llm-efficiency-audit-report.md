# Ponytail Local LLM Efficiency Audit Report

**Verdict:** The biggest efficiency target is not more caching; it is preventing known-bad smoke inputs and making the proven Qwen3.6 + RAG DB + alternate-port launch repeatable.

## Scope and evidence

- Worktrees/branches inspected:
  - `/Users/mccully/projects/joist-llm`: `main...origin/main`, dirty/untracked pre-existing docs/benchmark/.hermes state; treated as report-only target.
  - `/Users/mccully/projects/joist-llm-local-model-swap-wt`: `hermes/local-model-swap...origin/main [ahead 1]`, untracked `.hermes/` and `uv.lock` only.
  - `/Users/mccully/projects/mccully-construction-suite-local-chat-swap-wt`: `hermes/local-chat-swap`, clean.
- Docs read:
  - `/Users/mccully/projects/joist-llm/.hermes/plans/2026-06-23_103206-ponytail-local-llm-efficiency-audit-prompt.md`
  - `/Users/mccully/projects/joist-llm/docs/milestones/M1A-chat-smoke-handoff.md`
  - `/Users/mccully/projects/joist-llm/docs/milestones/M1-chat-swap.md`
  - `/Users/mccully/projects/joist-llm/docs/milestones/README.md`
- Tests/plans inspected:
  - `tests/test_endpoints.py`, `tests/test_anthropic_facade.py`, `tests/test_routing.py`, `tests/rag/test_service.py` shape via code paths.
  - Suite `web-application/tests/test_local_chat_client.py`, `shared-libraries/tests/test_claude_client.py`.
  - Smoke plans in `/Users/mccully/projects/joist-llm-local-model-swap-wt/.hermes/plans/2026-06-22_161822-m1-local-chat-smoke.md` and `2026-06-22_154918-local-model-swap.md`.
- Code inspected:
  - joist-llm: `config.py`, `routing.py`, `providers/openai.py`, `endpoints/chat.py`, `endpoints/anthropic_messages.py`, `anthropic_facade.py`, `main.py`, `schemas.py`, `rag/service.py`, `rag/embed.py`, `scripts/mlx_servers.sh`.
  - Suite: `shared-libraries/utilities/local_chat_client.py`, `shared-libraries/utilities/claude_client.py`, `docker-compose.yml`, `.env.example`.
- Non-goals:
  - No code changes or smoke execution.
  - No M2 document parsing work.
  - No local MLX startup, no port/process mutation, no Claude fallback call.

## Ranked findings

| Rank | Target file(s) | Inefficiency / friction | Why it matters | Simplest fix | Risk | Test/smoke command |
|---:|---|---|---|---|---|---|
| 1 | `src/joist_llm/schemas.py`, `src/joist_llm/anthropic_facade.py`, maybe `src/joist_llm/routing.py` | `model: "string"` and whitespace overrides are accepted and forwarded to MLX. Evidence: `ChatRequest.model` is raw `str | None`; `AnthropicMessagesRequest.model` is raw required `str`; `ModelRouter.model_for_task()` returns any truthy override. | This caused the known ugly smoke failure: MLX tried to resolve Hugging Face repo `string`. It is user-visible latency/noise, not a theoretical optimization. | Add a tiny Pydantic validator/helper rejecting/cleaning `""`, whitespace, and case-insensitive `"string"`; keep `/v1/messages.model` required for Anthropic shape. Also add tests. | Low | `cd /Users/mccully/projects/joist-llm-local-model-swap-wt && PYTHONPATH=src python3 -m pytest tests/test_schemas.py tests/test_anthropic_facade.py tests/test_endpoints.py -q` |
| 2 | `scripts/local_chat_smoke.sh` (new) or `scripts/mlx_servers.sh` + docs | Proven smoke launch is scattered across handoff docs: Qwen3.6 on `:7004`, joist API on alternate `:18090`, explicit `JOIST_LLM_RAG_DB_PATH`, explicit small/large model env. | Humans can still start a healthy API that fails `/chat` with missing RAG DB, or use occupied `8000/8080`. A one-command preflight removes more friction than runtime magic. | Add a tiny smoke/preflight script that verifies MLX `/v1/models`, verifies DB path exists, prints/optionally runs the known uvicorn command, and posts canonical `/chat` + `/v1/messages` payloads without `model: "string"`. | Low/Med; script should not stop services or assume ports are free. | `cd /Users/mccully/projects/joist-llm-local-model-swap-wt && bash -n scripts/local_chat_smoke.sh && PYTHONPATH=src python3 -m pytest tests/test_endpoints.py tests/test_anthropic_facade.py -q` |
| 3 | Suite `.env.example`, `docker-compose.yml`, `shared-libraries/utilities/local_chat_client.py` | Suite defaults point at `http://host.docker.internal:8000/v1`, while the live smoke handoff used joist-llm API `127.0.0.1:18090` because `8000/8080` were occupied. | Defaults are fine for normal Compose, but pilot docs/examples do not surface the alternate-port path where smoke actually succeeded. | Add comments/env examples for `JOIST_LLM_CHAT_URL=http://host.docker.internal:18090/v1` when host `8000` is occupied. Avoid changing default behavior unless product wants the alternate port as default. | Low | `cd /Users/mccully/projects/mccully-construction-suite-local-chat-swap-wt && PYTHONPATH=shared-libraries:web-application/src python3 -m pytest web-application/tests/test_local_chat_client.py shared-libraries/tests/test_claude_client.py -q` |
| 4 | `src/joist_llm/main.py`, `src/joist_llm/rag/service.py` | RAG DB path failure is only visible when the first retrieval happens; `get_retriever()` passes `Path(s.rag_db_path)` without resolving/logging. | In isolated worktrees this creates a confusing state: `/health` is OK, `/chat` fails with `RAG index unavailable`. | Later if docs/script are not enough: resolve and log/check the absolute DB path once in `get_retriever()` or `Retriever.__init__`. Do not search the filesystem. | Low | `cd /Users/mccully/projects/joist-llm-local-model-swap-wt && PYTHONPATH=src python3 -m pytest tests/test_endpoints.py tests/rag/test_service.py -q` |
| 5 | `src/joist_llm/endpoints/chat.py`, `src/joist_llm/main.py`, `src/joist_llm/rag/embed.py` | Tempting cache work is mostly already done: `get_settings()`, `get_provider()`, `get_router()`, `get_retriever()` are `@lru_cache`; `Retriever` holds DB path/embedder; `SentenceTransformerEmbedder` loads the model in `__init__`. | Adding another cache layer would add complexity without evidence. The per-request work is retrieval embedding/query and prompt string assembly, which are expected. | Skip provider/router/retriever caching. Maybe profile `load_prompt("chat_system")` later only if request latency shows file IO matters. | Low to skip | Existing focused endpoint/RAG tests if this is ever touched. |
| 6 | Suite `shared-libraries/utilities/local_chat_client.py`, joist `endpoints/anthropic_messages.py` | Tool/drop behavior is deliberate: suite drops tools before local `/v1/messages`, joist returns 501 if tools arrive. | This prevents double-grounding and avoids pretending the pilot supports Anthropic `tool_use`. Adding local tool emulation now would expand scope. | Skip local tool emulation for M1 pilot. Keep cloud fallback preserving tools on local failure. | Low to skip | `cd /Users/mccully/projects/mccully-construction-suite-local-chat-swap-wt && PYTHONPATH=shared-libraries:web-application/src python3 -m pytest web-application/tests/test_local_chat_client.py -q` |

## Do now: 1-3 small high-leverage fixes

### 1. Reject placeholder local chat models before MLX sees them

- Files:
  - `/Users/mccully/projects/joist-llm-local-model-swap-wt/src/joist_llm/schemas.py`
  - `/Users/mccully/projects/joist-llm-local-model-swap-wt/src/joist_llm/anthropic_facade.py`
  - Tests: `tests/test_schemas.py` or existing endpoint/facade tests.
- Smallest diff shape:

```python
from pydantic import BaseModel, field_validator

_PLACEHOLDER_MODELS = {"", "string"}


def clean_model(value: str | None) -> str | None:
    if value is None:
        return None
    stripped = value.strip()
    if stripped.lower() in _PLACEHOLDER_MODELS:
        raise ValueError("model must be omitted or set to a real model id")
    return stripped


class ChatRequest(BaseModel):
    messages: list[ChatMessage]
    model: str | None = None
    temperature: float = 0.7
    stream: bool = False

    @field_validator("model")
    @classmethod
    def validate_model(cls, value: str | None) -> str | None:
        return clean_model(value)
```

For `AnthropicMessagesRequest`, keep `model: str` required but apply the same `clean_model` and type as `str` after validation.

- Why now: Directly addresses the known `model: "string"` smoke failure and avoids a slow/ugly downstream MLX/HF error.
- Risk: Low. It rejects only obvious placeholders/blank values; real model IDs still pass.
- Test/smoke:

```bash
cd /Users/mccully/projects/joist-llm-local-model-swap-wt
PYTHONPATH=src python3 -m pytest tests/test_schemas.py tests/test_anthropic_facade.py tests/test_endpoints.py -q
```

### 2. Add a tiny local chat smoke/preflight script

- Files:
  - `/Users/mccully/projects/joist-llm-local-model-swap-wt/scripts/local_chat_smoke.sh` (new), or docs-only if the command is still too volatile.
- Smallest diff shape:

```bash
#!/usr/bin/env bash
set -euo pipefail

CHAT_MODEL=${JOIST_LLM_CHAT_MODEL:-mlx-community/Qwen3.6-35B-A3B-4bit}
MLX_URL=${JOIST_LLM_MLX_BASE_URL:-http://127.0.0.1:7004/v1}
API_URL=${JOIST_LLM_API_URL:-http://127.0.0.1:18090}
RAG_DB=${JOIST_LLM_RAG_DB_PATH:-/Users/mccully/projects/joist-llm/training-data/_derived/construction.db}

test -f "$RAG_DB" || { echo "missing RAG DB: $RAG_DB" >&2; exit 1; }
curl -fsS "$MLX_URL/models" | grep -F "$CHAT_MODEL" >/dev/null
curl -fsS "$API_URL/health" >/dev/null
# POST canonical /chat and /v1/messages payloads that omit Swagger's model:string.
```

- Why now: It packages the proven handoff into a repeatable check without adding runtime path discovery or service orchestration.
- Risk: Low/Med. Keep it read-only by default; do not stop services or occupy ports without an explicit flag.
- Test/smoke:

```bash
cd /Users/mccully/projects/joist-llm-local-model-swap-wt
bash -n scripts/local_chat_smoke.sh
```

### 3. Document alternate-port suite pilot config

- Files:
  - `/Users/mccully/projects/mccully-construction-suite-local-chat-swap-wt/.env.example`
  - Optional: `/Users/mccully/projects/mccully-construction-suite-local-chat-swap-wt/docker-compose.yml` comment only.
- Smallest diff shape:

```dotenv
# If host port 8000 is occupied during local smoke, launch joist-llm on 18090 and use:
# JOIST_LLM_CHAT_URL=http://host.docker.internal:18090/v1
JOIST_LLM_CHAT_URL=http://host.docker.internal:8000/v1
```

- Why now: Aligns suite pilot setup with the only known-good alternate-port smoke without changing production/default behavior.
- Risk: Low.
- Test/smoke:

```bash
cd /Users/mccully/projects/mccully-construction-suite-local-chat-swap-wt
PYTHONPATH=shared-libraries:web-application/src python3 -m pytest web-application/tests/test_local_chat_client.py shared-libraries/tests/test_claude_client.py -q
```

## Later

- Log or preflight the resolved RAG DB path once in `get_retriever()`/`Retriever.__init__` if the smoke script/docs do not stop `RAG index unavailable` confusion. Keep it to `Path(...).expanduser().resolve()` + existence log/check; no recursive discovery.
- Curate OpenAPI examples for `/chat` and `/v1/messages` so Swagger does not teach `model: "string"`. This is useful, but request validation is the stronger guard.
- Improve local fallback logging if 4xx user/config errors need to be distinguished from 503 local outages. Current suite fallback on `HTTPStatusError` is acceptable for pilot resilience, but it may hide actionable bad-request details.
- Add a wall-clock request timeout at the joist provider seam only if live smoke shows hangs; the suite client already has a 60s timeout.

## Skip: tempting but over-engineered

- Add a cache layer around provider/router/retriever — skipped because `main.py` already uses `@lru_cache` for settings/provider/router/retriever, and `Retriever` owns the expensive embedder instance.
- Add a model registry, Hugging Face validation call, or MLX discovery dependency — skipped because the immediate bug is obvious placeholder input, not unknown legitimate model IDs.
- Auto-discover `construction.db` across sibling worktrees — skipped because it bakes one developer's filesystem layout into runtime behavior; an explicit env/preflight is simpler and safer.
- Build a local Compose/service orchestration framework — skipped because the smoke only needs a few deterministic checks and known env vars.
- Emulate Anthropic tool use locally — skipped because suite intentionally drops tools before local `/v1/messages`, joist intentionally rejects tools, and cloud fallback preserves tools on local failure.
- Refactor `/v1/messages` compatibility broadly — skipped because the pilot only needs text messages, max_tokens, system, temperature, usage, and a conservative tools rejection.

## Open questions

- Should placeholder model validation reject only obvious placeholders (`""`, whitespace, `"string"`) or also reject other known Swagger-ish values such as `"model"`/`"example"`? Ponytail answer: start with the observed failure only.
- Should a future smoke script only check an already-running joist-llm API, or should it also start uvicorn behind an explicit `--start-api` flag?
- Should suite default remain `host.docker.internal:8000` with alternate-port comments, or should the pilot branch default switch to `18090` until the smoke is complete?
