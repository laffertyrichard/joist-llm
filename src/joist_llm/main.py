from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import StreamingResponse

from joist_llm.config import Settings
from joist_llm.endpoints.chat import handle_chat
from joist_llm.endpoints.parse import handle_parse
from joist_llm.endpoints.query import handle_query
from joist_llm.endpoints.transform import handle_transform
from joist_llm.providers.base import LLMProvider
from joist_llm.rag.embed import SentenceTransformerEmbedder
from joist_llm.rag.service import Retriever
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


@app.post("/transform", response_model=TransformResponse)
async def transform(request: TransformRequest) -> TransformResponse:
    return await handle_transform(request, get_provider(), get_router())


@app.get("/health")
async def health():
    return {"status": "ok"}
