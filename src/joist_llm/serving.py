from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any, Protocol
from urllib.parse import urlsplit

import httpx

from joist_llm.config import MLX_UAT_BASE_URL, MLX_UAT_MODEL, Settings


class ConfigurationError(RuntimeError):
    """Raised when the resolved serving configuration is unsafe or unavailable."""


class _ConnectionWriter(Protocol):
    def close(self) -> None: ...

    async def wait_closed(self) -> None: ...


ConnectionFactory = Callable[[str, int], Awaitable[tuple[Any, _ConnectionWriter]]]


@dataclass(frozen=True)
class CodingServingConfiguration:
    provider: str
    base_url: str
    model: str
    advertised_models: tuple[str, ...] = ()


def resolve_coding_serving_configuration(settings: Settings) -> CodingServingConfiguration:
    """Resolve the Phase 2 UAT serving tuple without provider/model fallback."""
    if settings.provider != "mlx":
        raise ConfigurationError(
            "Phase 2 coding requires JOIST_LLM_PROVIDER=mlx; "
            f"resolved provider is {settings.provider!r}"
        )
    base_url = settings.mlx_base_url.rstrip("/")
    if base_url != MLX_UAT_BASE_URL:
        raise ConfigurationError(
            "Phase 2 coding requires JOIST_LLM_MLX_BASE_URL="
            f"{MLX_UAT_BASE_URL}; resolved base URL is {base_url!r}"
        )
    if settings.coding_model != MLX_UAT_MODEL:
        raise ConfigurationError(
            "Phase 2 coding requires JOIST_LLM_CODING_MODEL="
            f"{MLX_UAT_MODEL}; resolved coding model is {settings.coding_model!r}"
        )
    return CodingServingConfiguration(
        provider=settings.provider,
        base_url=base_url,
        model=settings.coding_model,
    )


async def preflight_mlx_coding(
    settings: Settings,
    *,
    connection_factory: ConnectionFactory | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
    timeout_seconds: float = 5.0,
) -> CodingServingConfiguration:
    """Fail closed unless the configured MLX server advertises the coding model."""
    resolved = resolve_coding_serving_configuration(settings)
    parsed = urlsplit(resolved.base_url)
    host = parsed.hostname
    port = parsed.port
    if host != "127.0.0.1" or port != 7004:
        raise ConfigurationError(
            f"MLX UAT endpoint must resolve to 127.0.0.1:7004; got {host}:{port}"
        )

    connect = connection_factory or asyncio.open_connection
    try:
        _, writer = await asyncio.wait_for(connect(host, port), timeout=timeout_seconds)
        writer.close()
        await writer.wait_closed()
    except (OSError, TimeoutError) as exc:
        raise ConfigurationError(
            "MLX startup preflight failed: port 7004 is not reachable at 127.0.0.1"
        ) from exc

    models_url = f"{resolved.base_url}/models"
    try:
        async with httpx.AsyncClient(transport=transport, timeout=timeout_seconds) as client:
            response = await client.get(models_url)
            response.raise_for_status()
    except (httpx.HTTPError, TimeoutError) as exc:
        raise ConfigurationError(
            f"MLX startup preflight failed: GET {models_url} (/v1/models) did not succeed"
        ) from exc

    try:
        payload = response.json()
        data = payload["data"]
        if not isinstance(data, list):
            raise TypeError("data is not a list")
        advertised = tuple(
            item["id"]
            for item in data
            if isinstance(item, dict) and isinstance(item.get("id"), str)
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise ConfigurationError(
            f"MLX startup preflight failed: {models_url} returned an invalid model list"
        ) from exc

    if resolved.model not in advertised:
        available = ", ".join(advertised) if advertised else "none"
        raise ConfigurationError(
            "MLX startup preflight failed: server does not advertise configured coding model "
            f"{resolved.model!r}; advertised models: {available}"
        )
    return CodingServingConfiguration(
        provider=resolved.provider,
        base_url=resolved.base_url,
        model=resolved.model,
        advertised_models=advertised,
    )
