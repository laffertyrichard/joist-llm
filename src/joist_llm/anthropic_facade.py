from __future__ import annotations

from time import time_ns
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

from joist_llm.schemas import ChatMessage, CompletionResult, clean_model

ContentBlock = dict[str, Any]
AnthropicContent = str | list[ContentBlock]


class AnthropicMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: AnthropicContent


class AnthropicMessagesRequest(BaseModel):
    model: str
    max_tokens: int
    messages: list[AnthropicMessage]
    system: AnthropicContent | None = None
    temperature: float | None = None
    stream: bool = False
    tools: list[dict[str, Any]] | None = None

    @field_validator("model")
    @classmethod
    def validate_model(cls, value: str) -> str:
        cleaned = clean_model(value)
        if cleaned is None:
            raise ValueError("model must be set to a real model id")
        return cleaned


class AnthropicMessagesResponse(BaseModel):
    id: str = Field(default_factory=lambda: f"msg_{time_ns()}")
    type: Literal["message"] = "message"
    role: Literal["assistant"] = "assistant"
    content: list[ContentBlock]
    model: str
    stop_reason: str = "end_turn"
    usage: dict[str, int]


def anthropic_text(content: AnthropicContent | None) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    return "\n".join(
        block.get("text", "")
        for block in content
        if block.get("type") == "text" and block.get("text")
    )


def chat_messages_from_anthropic(request: AnthropicMessagesRequest) -> list[ChatMessage]:
    messages: list[ChatMessage] = []
    system = anthropic_text(request.system)
    if system:
        messages.append(ChatMessage(role="system", content=system))
    messages.extend(
        ChatMessage(role=message.role, content=anthropic_text(message.content))
        for message in request.messages
    )
    return messages


def anthropic_usage(usage: dict[str, int]) -> dict[str, int]:
    return {
        "input_tokens": int(usage.get("input_tokens", 0)),
        "output_tokens": int(usage.get("output_tokens", 0)),
        "cache_creation_input_tokens": int(usage.get("cache_creation_input_tokens", 0)),
        "cache_read_input_tokens": int(usage.get("cache_read_input_tokens", 0)),
    }


def response_from_completion(
    result: CompletionResult,
    request_model: str,
) -> AnthropicMessagesResponse:
    return AnthropicMessagesResponse(
        content=[{"type": "text", "text": result.content}],
        model=result.model or request_model,
        usage=anthropic_usage(result.usage),
    )
