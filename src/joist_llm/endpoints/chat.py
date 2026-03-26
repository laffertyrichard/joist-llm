from __future__ import annotations

import json

from fastapi.responses import StreamingResponse

from joist_llm.prompts import load_prompt
from joist_llm.providers.base import LLMProvider
from joist_llm.routing import ModelRouter
from joist_llm.schemas import ChatMessage, ChatRequest, CompletionResult


async def _stream_events(
    provider: LLMProvider,
    messages: list[ChatMessage],
    model: str,
    temperature: float,
):
    """Yield SSE events from the provider stream."""
    async for token in provider.stream(
        messages=messages,
        model=model,
        temperature=temperature,
    ):
        payload = json.dumps({"token": token})
        yield f"data: {payload}\n\n"
    yield "data: [DONE]\n\n"


async def handle_chat(
    request: ChatRequest,
    provider: LLMProvider,
    model_router: ModelRouter,
) -> StreamingResponse | CompletionResult:
    model = request.model or model_router.model_for_task("chat")

    # Prepend system prompt if not already present
    messages = list(request.messages)
    if not any(m.role == "system" for m in messages):
        system_prompt = load_prompt("chat_system")
        messages.insert(0, ChatMessage(role="system", content=system_prompt))

    if request.stream:
        return StreamingResponse(
            _stream_events(provider, messages, model, request.temperature),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    result = await provider.complete(
        messages=messages,
        model=model,
        temperature=request.temperature,
    )
    return result
