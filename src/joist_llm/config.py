from __future__ import annotations

from typing import Literal

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Configuration for joist-llm service."""

    model_config = {"env_prefix": "JOIST_LLM_"}

    # Provider backend
    provider: Literal["ollama", "openai", "anthropic"] = "ollama"

    # Ollama settings
    ollama_base_url: str = "http://localhost:11434/v1"

    # Cloud API keys (only needed if provider != ollama)
    openai_api_key: str = ""
    anthropic_api_key: str = ""

    # Model assignments (update after benchmarking)
    large_model: str = "qwen2.5:32b"
    small_model: str = "qwen2.5:7b"
    vision_model: str = "llava:13b"

    # Inference defaults
    default_temperature: float = 0.1
    chat_temperature: float = 0.3

    # Server
    host: str = "0.0.0.0"
    port: int = 8100
