from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, AsyncIterator

from openai import AsyncOpenAI

from joist_llm.schemas import ChatMessage, CompletionResult


@dataclass
class OpenAIProvider:
    """LLM provider backed by the OpenAI API (or any OpenAI-compatible server)."""

    api_key: str = ""
    base_url: str = ""
    extra_body: dict[str, Any] = field(default_factory=dict)
    _client: AsyncOpenAI = field(init=False, repr=False)

    def __post_init__(self) -> None:
        # OpenAI-compatible local servers do not authenticate. Newer SDK releases
        # reject an empty key during client construction, so use a non-secret sentinel
        # only when a caller explicitly supplied a compatible base URL.
        api_key = self.api_key or ("not-needed" if self.base_url else "")
        kwargs: dict = {"api_key": api_key}
        if self.base_url:
            kwargs["base_url"] = self.base_url
        self._client = AsyncOpenAI(**kwargs)

    async def complete(
        self,
        messages: list[ChatMessage],
        model: str,
        temperature: float = 0.7,
        json_mode: bool = False,
        max_tokens: int | None = None,
    ) -> CompletionResult:
        kwargs: dict = {
            "model": model,
            "messages": [m.model_dump() for m in messages],
            "temperature": temperature,
        }
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        if max_tokens is not None:
            kwargs["max_tokens"] = max_tokens
        if self.extra_body:
            kwargs["extra_body"] = self.extra_body

        resp = await self._client.chat.completions.create(**kwargs)
        choice = resp.choices[0]
        usage = {}
        if resp.usage:
            usage = {
                "prompt_tokens": resp.usage.prompt_tokens,
                "completion_tokens": resp.usage.completion_tokens,
            }
        return CompletionResult(
            content=choice.message.content or "",
            model=model,
            usage=usage,
        )

    async def stream(
        self,
        messages: list[ChatMessage],
        model: str,
        temperature: float = 0.7,
        max_tokens: int | None = None,
    ) -> AsyncIterator[str]:
        resp = await self._client.chat.completions.create(
            model=model,
            messages=[m.model_dump() for m in messages],
            temperature=temperature,
            stream=True,
            **({"max_tokens": max_tokens} if max_tokens is not None else {}),
            **({"extra_body": self.extra_body} if self.extra_body else {}),
        )
        async for chunk in resp:
            if chunk.choices and chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content
