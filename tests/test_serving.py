import asyncio

import httpx
import pytest

from joist_llm.config import MLX_UAT_BASE_URL, MLX_UAT_MODEL, Settings
from joist_llm.serving import (
    ConfigurationError,
    preflight_mlx_coding,
    resolve_coding_serving_configuration,
)


class _Writer:
    def close(self) -> None:
        pass

    async def wait_closed(self) -> None:
        pass


async def _reachable(host: str, port: int):
    assert host == "127.0.0.1"
    assert port == 7004
    return asyncio.StreamReader(), _Writer()


def _settings(**overrides) -> Settings:
    values = {
        "provider": "mlx",
        "mlx_base_url": MLX_UAT_BASE_URL,
        "coding_model": MLX_UAT_MODEL,
        **overrides,
    }
    return Settings(_env_file=None, **values)


def _models_transport(*model_ids: str, status_code: int = 200) -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == f"{MLX_UAT_BASE_URL}/models"
        return httpx.Response(
            status_code,
            json={"object": "list", "data": [{"id": model_id} for model_id in model_ids]},
        )

    return httpx.MockTransport(handler)


def test_coding_routing_uses_dedicated_mlx_model_not_stale_large_default() -> None:
    from joist_llm.routing import ModelRouter

    settings = _settings(large_model="mistral-small:24b")

    assert ModelRouter(settings).model_for_task("coding") == MLX_UAT_MODEL


def test_mlx_configuration_rejects_stale_ollama_model() -> None:
    settings = _settings(coding_model="mistral-small:24b")

    with pytest.raises(ConfigurationError, match="coding model"):
        resolve_coding_serving_configuration(settings)


async def test_preflight_verifies_port_models_and_resolved_configuration() -> None:
    resolved = await preflight_mlx_coding(
        _settings(),
        connection_factory=_reachable,
        transport=_models_transport(MLX_UAT_MODEL),
    )

    assert resolved.provider == "mlx"
    assert resolved.base_url == MLX_UAT_BASE_URL
    assert resolved.model == MLX_UAT_MODEL
    assert resolved.advertised_models == (MLX_UAT_MODEL,)


async def test_preflight_fails_before_session_when_port_is_unreachable() -> None:
    async def unreachable(host: str, port: int):
        raise OSError("connection refused")

    with pytest.raises(ConfigurationError, match="port 7004 is not reachable"):
        await preflight_mlx_coding(
            _settings(),
            connection_factory=unreachable,
            transport=_models_transport(MLX_UAT_MODEL),
        )


async def test_preflight_fails_before_session_when_models_endpoint_fails() -> None:
    with pytest.raises(ConfigurationError, match="/v1/models"):
        await preflight_mlx_coding(
            _settings(),
            connection_factory=_reachable,
            transport=_models_transport(status_code=503),
        )


async def test_preflight_fails_before_session_when_configured_model_is_missing() -> None:
    with pytest.raises(ConfigurationError, match="does not advertise configured coding model"):
        await preflight_mlx_coding(
            _settings(),
            connection_factory=_reachable,
            transport=_models_transport("mlx-community/other-model"),
        )


async def test_application_lifespan_runs_mlx_preflight_before_serving(monkeypatch) -> None:
    import joist_llm.main as main_module

    expected = await preflight_mlx_coding(
        _settings(),
        connection_factory=_reachable,
        transport=_models_transport(MLX_UAT_MODEL),
    )
    calls = 0

    async def preflight(settings):
        nonlocal calls
        calls += 1
        return expected

    monkeypatch.setattr(main_module, "get_settings", _settings)
    monkeypatch.setattr(main_module, "preflight_mlx_coding", preflight)

    async with main_module.lifespan(main_module.app):
        assert main_module.app.state.coding_serving_preflight == expected

    assert calls == 1
