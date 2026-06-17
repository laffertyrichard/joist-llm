from __future__ import annotations

import json
from typing import AsyncGenerator

from fastapi import HTTPException
from fastapi.responses import StreamingResponse

from joist_llm.prompts import load_prompt
from joist_llm.providers.base import LLMProvider
from joist_llm.rag.service import IndexUnavailableError, RetrievedContext, Retriever
from joist_llm.routing import ModelRouter
from joist_llm.schemas import ChatMessage, ChatRequest, CompletionResult


def _grounded_system_prompt(ctx: RetrievedContext) -> str:
    base = load_prompt("chat_system")
    if not ctx.grounded:
        return base
    return (
        f"{base}\n\nRetrieved reference material from past proposals and specs "
        f"(cite when used):\n{ctx.block}"
    )


async def _stream_events(
    provider: LLMProvider,
    messages: list[ChatMessage],
    model: str,
    temperature: float,
    sources: list[dict],
    grounded: bool,
    max_tokens: int | None,
) -> AsyncGenerator[str, None]:
    async for token in provider.stream(
        messages=messages, model=model, temperature=temperature, max_tokens=max_tokens
    ):
        yield f"data: {json.dumps({'token': token})}\n\n"
    yield f"data: {json.dumps({'sources': sources, 'grounded': grounded})}\n\n"
    yield "data: [DONE]\n\n"


async def handle_chat(
    request: ChatRequest,
    provider: LLMProvider,
    model_router: ModelRouter,
    retriever: Retriever,
) -> StreamingResponse | CompletionResult:
    model = request.model or model_router.model_for_task("chat")

    last_user = next((m.content for m in reversed(request.messages) if m.role == "user"), "")
    try:
        ctx = (
            retriever.retrieve_context(last_user) if last_user else RetrievedContext("", [], False)
        )
    except IndexUnavailableError as e:
        raise HTTPException(status_code=503, detail=f"RAG index unavailable: {e}")

    # API contract: client-supplied system messages are intentionally dropped so
    # server-side grounding (chat_system.txt + retrieved block) always reaches the
    # model. Callers cannot override the system prompt on this grounded surface.
    messages = [m for m in request.messages if m.role != "system"]
    messages.insert(0, ChatMessage(role="system", content=_grounded_system_prompt(ctx)))

    max_tokens = model_router.settings.max_output_tokens

    if request.stream:
        return StreamingResponse(
            _stream_events(
                provider, messages, model, request.temperature, ctx.sources, ctx.grounded,
                max_tokens,
            ),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    result = await provider.complete(
        messages=messages, model=model, temperature=request.temperature, max_tokens=max_tokens
    )
    result.sources = ctx.sources
    result.grounded = ctx.grounded
    return result
