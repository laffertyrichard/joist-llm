from joist_llm.config import Settings
from joist_llm.providers.openai import OpenAIProvider
from joist_llm.routing import ModelRouter, build_provider


def test_router_returns_large_model_for_parse():
    settings = Settings(large_model="qwen2.5:32b", small_model="qwen2.5:7b")
    router = ModelRouter(settings)
    assert router.model_for_task("parse") == "qwen2.5:32b"


def test_router_returns_small_model_for_chat():
    settings = Settings(large_model="qwen2.5:32b", small_model="qwen2.5:7b")
    router = ModelRouter(settings)
    assert router.model_for_task("chat") == "qwen2.5:7b"


def test_router_returns_vision_model_for_vision():
    settings = Settings(vision_model="llava:13b")
    router = ModelRouter(settings)
    assert router.model_for_task("vision") == "llava:13b"


def test_router_returns_small_model_for_query():
    settings = Settings(small_model="gemma3:12b")
    router = ModelRouter(settings)
    assert router.model_for_task("query") == "gemma3:12b"


def test_router_returns_large_model_for_transform():
    settings = Settings(large_model="mistral-small:24b")
    router = ModelRouter(settings)
    assert router.model_for_task("transform") == "mistral-small:24b"


def test_router_explicit_model_overrides_task_routing():
    settings = Settings(large_model="qwen2.5:32b", small_model="qwen2.5:7b")
    router = ModelRouter(settings)
    assert router.model_for_task("parse", override="phi4:14b") == "phi4:14b"


def test_settings_has_rag_defaults():
    s = Settings()
    assert s.rag_db_path == "training-data/_derived/construction.db"
    assert s.rag_top_k == 5
    assert s.rag_embed_model == "BAAI/bge-small-en-v1.5"
    assert s.mlx_base_url == "http://127.0.0.1:7004/v1"


def test_build_provider_mlx_disables_thinking():
    s = Settings(provider="mlx", mlx_base_url="http://127.0.0.1:7004/v1")
    p = build_provider(s)
    assert isinstance(p, OpenAIProvider)
    assert p.base_url == "http://127.0.0.1:7004/v1"
    assert p.extra_body == {"chat_template_kwargs": {"enable_thinking": False}}
