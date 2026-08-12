from __future__ import annotations

from typing import Literal

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Configuration for joist-llm service."""

    model_config = {"env_prefix": "JOIST_LLM_"}

    # Provider backend
    provider: Literal["ollama", "openai", "anthropic", "zai", "mlx"] = "ollama"

    # Ollama settings
    ollama_base_url: str = "http://localhost:11434/v1"

    # Cloud API keys (only needed if provider != ollama)
    openai_api_key: str = ""
    anthropic_api_key: str = ""
    zai_api_key: str = ""
    zai_base_url: str = "https://api.z.ai/api/paas/v4"

    # Model assignments (update after benchmarking)
    large_model: str = "mistral-small:24b"
    small_model: str = "qwen2.5:7b"
    vision_model: str = "gemma3:12b"

    # RAG retrieval
    # relative to launch CWD (project root)
    rag_db_path: str = "training-data/_derived/construction.db"
    rag_top_k: int = 5
    rag_embed_model: str = "BAAI/bge-small-en-v1.5"

    # Local MLX (Stage 2): OpenAI-compatible Qwen3.6 server
    mlx_base_url: str = "http://127.0.0.1:7004/v1"

    # Inference defaults
    default_temperature: float = 0.1
    chat_temperature: float = 0.3
    # Output cap forwarded to the provider. MLX (mlx_lm.server) defaults to ~512
    # tokens, which truncates structured /query JSON mid-string; set a real ceiling.
    max_output_tokens: int = 8192

    # Local cleanup-agent state and the established Hugging Face/MLX cache root.
    agent_state_path: str = "~/.local/state/joist/sessions"
    hf_cache_path: str = "~/.cache/huggingface/hub"

    # Server
    host: str = "0.0.0.0"
    port: int = 8100
