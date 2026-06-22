from __future__ import annotations

import json
import logging
from typing import AsyncGenerator

from fastapi import HTTPException
from fastapi.responses import StreamingResponse

from joist_llm.prompts import load_prompt
from joist_llm.providers.base import LLMProvider
from joist_llm.rag.service import RetrievedContext, Retriever
from joist_llm.routing import ModelRouter
from joist_llm.schemas import ChatMessage, ChatRequest, CompletionResult

logger = logging.getLogger(__name__)


def _grounded_system_prompt(ctx: RetrievedContext) -> str:
    base = load_prompt("chat_system")
    if not ctx.grounded:
        return base
    return (
        f"{base}\n\nRetrieved reference material from past proposals and specs "
        f"(cite when used):\n{ctx.block}"
    )


async def complete_with_retry(
    provider: LLMProvider,
    messages: list[ChatMessage],
    model: str,
    temperature: float,
    max_tokens: int | None,
) -> CompletionResult:
    last_error: Exception | None = None
    for attempt in range(2):
        try:
            result = await provider.complete(
                messages=messages,
                model=model,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            if result.content.strip():
                if attempt:
                    logger.info("local chat provider recovered after empty output retry")
                return result
            last_error = RuntimeError("empty local provider output")
        except Exception as exc:  # noqa: BLE001 - provider SDKs raise varied transport errors
            last_error = exc
        if attempt == 0:
            logger.warning("retrying local chat provider after failure: %s", last_error)

    raise HTTPException(
        status_code=503,
        detail=f"local chat provider unavailable: {last_error}",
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
    try:
        emitted = False
        async for token in provider.stream(
            messages=messages, model=model, temperature=temperature, max_tokens=max_tokens
        ):
            emitted = emitted or bool(token.strip())
            yield f"data: {json.dumps({'token': token})}\n\n"
        if not emitted:
            yield f"data: {json.dumps({'error': 'local chat provider returned empty output'})}\n\n"
    except Exception as exc:  # noqa: BLE001 - provider SDKs raise varied transport errors
        logger.warning("local chat streaming provider failed: %s", exc)
        yield f"data: {json.dumps({'error': 'local chat provider unavailable'})}\n\n"
        yield "data: [DONE]\n\n"
        return
    yield f"data: {json.dumps({'sources': sources, 'grounded': grounded})}\n\n"
    yield "data: [DONE]\n\n"


def retrieval_query(messages: list[ChatMessage]) -> str:
    relevant = [message for message in messages if message.role in {"user", "assistant"}]
    if not relevant or not any(message.role == "user" for message in relevant):
        return ""
    selected = relevant[-6:]
    lines = [f"{message.role}: {message.content.strip()}" for message in selected if message.content.strip()]
    return "\n".join(lines)[-900:]


def build_grounded_chat_messages(
    messages: list[ChatMessage],
    retriever: Retriever,
    query: str,
) -> tuple[list[ChatMessage], RetrievedContext]:
    ctx = retriever.retrieve_context(query) if query else RetrievedContext("", [], False)

    grounded_messages = [m for m in messages if m.role != "system"]
    grounded_messages.insert(0, ChatMessage(role="system", content=_grounded_system_prompt(ctx)))
    return grounded_messages, ctx


async def handle_chat(
    request: ChatRequest,
    provider: LLMProvider,
    model_router: ModelRouter,
    retriever: Retriever,
) -> StreamingResponse | CompletionResult:
    model = request.model or model_router.model_for_task("chat")
    messages, ctx = build_grounded_chat_messages(
        request.messages,
        retriever,
        retrieval_query(request.messages),
    )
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

    result = await complete_with_retry(
        provider=provider,
        messages=messages,
        model=model,
        temperature=request.temperature,
        max_tokens=max_tokens,
    )
    result.sources = ctx.sources
    result.grounded = ctx.grounded
    return result
