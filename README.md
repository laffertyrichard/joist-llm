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
JOIST_LLM_MAX_OUTPUT_TOKENS=8192   # raise from MLX's ~512 default to avoid truncated JSON
```

Cloud providers also need the matching key: `JOIST_LLM_ANTHROPIC_API_KEY`,
`JOIST_LLM_OPENAI_API_KEY`, or `JOIST_LLM_ZAI_API_KEY`.

The router (`src/joist_llm/routing.py`) picks large/small/vision models per request.

## Local MLX

```bash
scripts/mlx_servers.sh             # launch OpenAI-compatible MLX server(s)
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

## Tests

```bash
pytest                  # excludes nothing by default
pytest -m "not slow"    # skip model-download / hardware integration tests
ruff check . && ruff format .
```
