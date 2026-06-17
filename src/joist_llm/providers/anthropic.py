from __future__ import annotations

from dataclasses import dataclass, field
from typing import AsyncIterator

from anthropic import AsyncAnthropic

from joist_llm.schemas import ChatMessage, CompletionResult


@dataclass
class AnthropicProvider:
    """LLM provider backed by the Anthropic API."""

    api_key: str = ""
    _client: AsyncAnthropic = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._client = AsyncAnthropic(api_key=self.api_key)

    async def complete(
        self,
        messages: list[ChatMessage],
        model: str,
        temperature: float = 0.7,
        json_mode: bool = False,
        max_tokens: int | None = None,
    ) -> CompletionResult:
        # Anthropic separates system messages from the messages list
        system_text = ""
        chat_messages = []
        for m in messages:
            if m.role == "system":
                system_text = m.content
            else:
                chat_messages.append(m.model_dump())

        kwargs: dict = {
            "model": model,
            "max_tokens": max_tokens or 4096,
            "messages": chat_messages,
            "temperature": temperature,
        }
        if system_text:
            kwargs["system"] = system_text

        resp = await self._client.messages.create(**kwargs)
        return CompletionResult(
            content=resp.content[0].text,
            model=model,
            usage={
                "prompt_tokens": resp.usage.input_tokens,
                "completion_tokens": resp.usage.output_tokens,
            },
        )

    async def stream(
        self,
        messages: list[ChatMessage],
        model: str,
        temperature: float = 0.7,
        max_tokens: int | None = None,
    ) -> AsyncIterator[str]:
        system_text = ""
        chat_messages = []
        for m in messages:
            if m.role == "system":
                system_text = m.content
            else:
                chat_messages.append(m.model_dump())

        kwargs: dict = {
            "model": model,
            "max_tokens": max_tokens or 4096,
            "messages": chat_messages,
            "temperature": temperature,
        }
        if system_text:
            kwargs["system"] = system_text

        async with self._client.messages.stream(**kwargs) as stream:
            async for text in stream.text_stream:
                yield text
