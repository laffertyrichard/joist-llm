from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse

from joist_llm.agent.coding_model import ModelCodingAgent
from joist_llm.agent.runtime import AgentRuntime
from joist_llm.anthropic_facade import AnthropicMessagesRequest, AnthropicMessagesResponse
from joist_llm.config import Settings
from joist_llm.endpoints.agent import router as agent_router
from joist_llm.endpoints.chat import handle_chat
from joist_llm.endpoints.anthropic_messages import handle_anthropic_messages
from joist_llm.endpoints.parse import handle_parse
from joist_llm.endpoints.query import handle_query
from joist_llm.endpoints.transform import handle_transform
from joist_llm.providers.base import LLMProvider
from joist_llm.rag.embed import SentenceTransformerEmbedder
from joist_llm.rag.service import IndexUnavailableError, Retriever
from joist_llm.routing import ModelRouter, build_provider
from joist_llm.schemas import (
    ChatRequest,
    CompletionResult,
    ParseRequest,
    ParseResponse,
    QueryRequest,
    QueryResponse,
    TransformRequest,
    TransformResponse,
)
from joist_llm.serving import CodingServingConfiguration, preflight_mlx_coding


@asynccontextmanager
async def lifespan(application: FastAPI) -> AsyncIterator[None]:
    """Validate the configured local serving model before accepting requests."""
    settings = get_settings()
    application.state.coding_serving_preflight = None
    if settings.provider == "mlx":
        application.state.coding_serving_preflight = await preflight_mlx_coding(settings)
    yield


app = FastAPI(title="Joist LLM Service", version="0.1.0", lifespan=lifespan)
app.include_router(agent_router)


@app.exception_handler(IndexUnavailableError)
async def index_unavailable_handler(_request: Request, exc: IndexUnavailableError) -> JSONResponse:
    return JSONResponse(
        status_code=503,
        content={"detail": f"RAG index unavailable: {exc}"},
    )


@lru_cache
def get_settings() -> Settings:
    return Settings()


@lru_cache
def get_provider() -> LLMProvider:
    return build_provider(get_settings())


@lru_cache
def get_router() -> ModelRouter:
    return ModelRouter(get_settings())


@lru_cache
def get_agent_runtime() -> AgentRuntime:
    settings = get_settings()
    coding_agent = None
    if settings.provider == "mlx":
        coding_agent = ModelCodingAgent(
            get_provider(),
            get_router().model_for_task("coding"),
            max_tokens=settings.max_output_tokens,
        )
    return AgentRuntime(
        cache_root=Path(settings.hf_cache_path).expanduser(),
        state_root=Path(settings.agent_state_path).expanduser(),
        coding_agent=coding_agent,
        coding_workspace_roots={
            Path(value.strip()).expanduser()
            for value in settings.agent_workspace_roots.split(",")
            if value.strip()
        },
    )


@lru_cache
def get_retriever() -> Retriever:
    s = get_settings()
    return Retriever(
        Path(s.rag_db_path),
        SentenceTransformerEmbedder(s.rag_embed_model),
        s.rag_top_k,
    )


@app.post("/parse", response_model=ParseResponse)
async def parse_document(request: ParseRequest) -> ParseResponse:
    return await handle_parse(request, get_provider(), get_router())


@app.post("/query", response_model=QueryResponse)
async def query(request: QueryRequest) -> QueryResponse:
    return await handle_query(request, get_provider(), get_router(), get_retriever())


@app.post("/chat", response_model=None)
async def chat(request: ChatRequest) -> CompletionResult | StreamingResponse:
    return await handle_chat(request, get_provider(), get_router(), get_retriever())


@app.post("/v1/messages", response_model=AnthropicMessagesResponse)
async def anthropic_messages(request: AnthropicMessagesRequest) -> AnthropicMessagesResponse:
    return await handle_anthropic_messages(request, get_provider(), get_router(), get_retriever())


@app.post("/transform", response_model=TransformResponse)
async def transform(request: TransformRequest) -> TransformResponse:
    return await handle_transform(request, get_provider(), get_router())


@app.get("/workspace", response_class=FileResponse)
async def agent_workspace() -> FileResponse:
    return FileResponse(Path(__file__).with_name("static") / "agent.html")


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.get("/health/configuration")
async def health_configuration() -> dict[str, str | list[str]]:
    """Expose only the non-secret serving tuple proven during startup."""
    settings = get_settings()
    preflight: CodingServingConfiguration | None = getattr(
        app.state, "coding_serving_preflight", None
    )
    return {
        "provider": settings.provider,
        "base_url": settings.mlx_base_url if settings.provider == "mlx" else "not-mlx",
        "coding_model": get_router().model_for_task("coding"),
        "startup_preflight": "passed" if preflight is not None else "not-run",
        "advertised_models": list(preflight.advertised_models) if preflight else [],
    }
