from __future__ import annotations

from fastapi import HTTPException

from joist_llm.anthropic_facade import (
    AnthropicMessagesRequest,
    AnthropicMessagesResponse,
    chat_messages_from_anthropic,
    response_from_completion,
)
from joist_llm.endpoints.chat import (
    build_grounded_chat_messages,
    complete_with_retry,
    retrieval_query,
)
from joist_llm.providers.base import LLMProvider
from joist_llm.rag.service import Retriever
from joist_llm.routing import ModelRouter


async def handle_anthropic_messages(
    request: AnthropicMessagesRequest,
    provider: LLMProvider,
    model_router: ModelRouter,
    retriever: Retriever,
) -> AnthropicMessagesResponse:
    if request.tools:
        raise HTTPException(
            status_code=501,
            detail="Local Anthropic messages facade does not support tool calls yet.",
        )

    incoming_messages = chat_messages_from_anthropic(request)
    query = retrieval_query(incoming_messages)
    messages, _ctx = build_grounded_chat_messages(incoming_messages, retriever, query)
    result = await complete_with_retry(
        provider=provider,
        messages=messages,
        model=request.model or model_router.model_for_task("chat"),
        temperature=(
            request.temperature
            if request.temperature is not None
            else model_router.settings.chat_temperature
        ),
        max_tokens=request.max_tokens,
    )
    return response_from_completion(result, request_model=request.model)
