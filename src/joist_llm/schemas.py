from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, field_validator

_PLACEHOLDER_MODELS = {"", "string"}


def clean_model(value: str | None) -> str | None:
    if value is None:
        return None
    stripped = value.strip()
    if stripped.lower() in _PLACEHOLDER_MODELS:
        raise ValueError("model must be omitted or set to a real model id")
    return stripped


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    messages: list[ChatMessage]
    model: str | None = None
    temperature: float = 0.7
    stream: bool = False

    @field_validator("model")
    @classmethod
    def validate_model(cls, value: str | None) -> str | None:
        return clean_model(value)


class CompletionResult(BaseModel):
    content: str
    model: str
    usage: dict[str, int] = {}
    sources: list[dict[str, Any]] = []
    grounded: bool = True


class ParseRequest(BaseModel):
    text: str | None = None
    file_path: str | None = None
    output_schema: dict[str, Any] = {}


class ParseResponse(BaseModel):
    parsed: dict[str, Any]
    raw_response: str
    model: str


class TransformRequest(BaseModel):
    text: str
    target_schema: dict[str, Any]


class TransformResponse(BaseModel):
    transformed: dict[str, Any]
    raw_response: str
    model: str


class QueryRequest(BaseModel):
    question: str
    context: dict[str, Any] = {}


class QueryResponse(BaseModel):
    answer: dict[str, Any]
    raw_response: str
    model: str
    sources: list[dict[str, Any]] = []
    grounded: bool = True
