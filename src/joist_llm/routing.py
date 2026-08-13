from __future__ import annotations

from dataclasses import dataclass

from joist_llm.config import Settings
from joist_llm.providers import (
    AnthropicProvider,
    LLMProvider,
    OllamaProvider,
    OpenAIProvider,
)

TASK_MODEL_MAP = {
    "parse": "large",
    "transform": "large",
    "query": "small",
    "chat": "small",
    "vision": "vision",
    "coding": "coding",
}


@dataclass
class ModelRouter:
    """Routes tasks to the appropriate model."""

    settings: Settings

    def model_for_task(self, task: str, override: str | None = None) -> str:
        if override:
            return override
        size = TASK_MODEL_MAP.get(task, "small")
        return getattr(self.settings, f"{size}_model")


def build_provider(settings: Settings) -> LLMProvider:
    """Build the configured LLM provider."""
    if settings.provider == "ollama":
        return OllamaProvider(base_url=settings.ollama_base_url)
    if settings.provider == "openai":
        return OpenAIProvider(api_key=settings.openai_api_key)
    if settings.provider == "anthropic":
        return AnthropicProvider(api_key=settings.anthropic_api_key)
    if settings.provider == "zai":
        return OpenAIProvider(api_key=settings.zai_api_key, base_url=settings.zai_base_url)
    if settings.provider == "mlx":
        return OpenAIProvider(
            api_key="not-needed",
            base_url=settings.mlx_base_url,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )
    raise ValueError(f"Unknown provider: {settings.provider}")
