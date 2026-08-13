from pathlib import Path

import pytest

from joist_llm.config import (
    MLX_UAT_BASE_URL,
    MLX_UAT_MODEL,
    REPOSITORY_DOTENV,
    Settings,
)

_CONFIG_ENV_KEYS = (
    "JOIST_LLM_PROVIDER",
    "JOIST_LLM_MLX_BASE_URL",
    "JOIST_LLM_CODING_MODEL",
)


def _clear_config_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in _CONFIG_ENV_KEYS:
        monkeypatch.delenv(key, raising=False)


def test_repository_dotenv_is_the_configured_settings_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_config_environment(monkeypatch)
    dotenv = tmp_path / ".env"
    dotenv.write_text(
        "JOIST_LLM_PROVIDER=mlx\n"
        "JOIST_LLM_MLX_BASE_URL=http://127.0.0.1:7004/v1\n"
        "JOIST_LLM_CODING_MODEL=mlx-community/Qwen3.6-35B-A3B-4bit\n"
    )

    settings = Settings(_env_file=dotenv)

    assert Settings.model_config["env_file"] == REPOSITORY_DOTENV
    assert settings.provider == "mlx"
    assert settings.mlx_base_url == MLX_UAT_BASE_URL
    assert settings.coding_model == MLX_UAT_MODEL


def test_shell_environment_overrides_repository_dotenv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_config_environment(monkeypatch)
    dotenv = tmp_path / ".env"
    dotenv.write_text(
        "JOIST_LLM_PROVIDER=ollama\n"
        "JOIST_LLM_MLX_BASE_URL=http://127.0.0.1:7999/v1\n"
        "JOIST_LLM_CODING_MODEL=dotenv-model\n"
    )
    monkeypatch.setenv("JOIST_LLM_PROVIDER", "mlx")
    monkeypatch.setenv("JOIST_LLM_MLX_BASE_URL", MLX_UAT_BASE_URL)
    monkeypatch.setenv("JOIST_LLM_CODING_MODEL", MLX_UAT_MODEL)

    settings = Settings(_env_file=dotenv)

    assert settings.provider == "mlx"
    assert settings.mlx_base_url == MLX_UAT_BASE_URL
    assert settings.coding_model == MLX_UAT_MODEL


def test_application_defaults_are_used_without_shell_or_dotenv(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_config_environment(monkeypatch)

    settings = Settings(_env_file=None)

    assert settings.provider == "ollama"
    assert settings.mlx_base_url == MLX_UAT_BASE_URL
    assert settings.coding_model == MLX_UAT_MODEL
