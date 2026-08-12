from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse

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

app = FastAPI(title="Joist LLM Service", version="0.1.0")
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
    return AgentRuntime(
        cache_root=Path(settings.hf_cache_path).expanduser(),
        state_root=Path(settings.agent_state_path).expanduser(),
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
