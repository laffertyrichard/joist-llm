from pathlib import Path

from httpx import ASGITransport, AsyncClient

from joist_llm.agent.coding_model import ModelCodingAgent
from joist_llm.agent.coding_workspace import CodingWorkspaceContext
from joist_llm.agent.workspace import WorkspaceSnapshot
from joist_llm.config import MLX_UAT_MODEL
from joist_llm.endpoints.agent import (
    get_agent_runtime_dependency,
    require_coding_access,
)
from joist_llm.main import app
from joist_llm.schemas import CompletionResult
from joist_llm.serving import ConfigurationError


class _RecordingProvider:
    def __init__(self) -> None:
        self.models: list[str] = []

    async def complete(
        self, messages, model, temperature=0.7, json_mode=False, max_tokens=None
    ) -> CompletionResult:
        self.models.append(model)
        return CompletionResult(
            content=(
                '{"summary":"inspect only","intended_behavior":[],"actions":[],'
                '"validation":[],"edits":[]}'
            ),
            model=model,
        )


async def test_coding_planner_invokes_the_configured_mlx_model(tmp_path: Path) -> None:
    provider = _RecordingProvider()
    context = CodingWorkspaceContext(
        snapshot=WorkspaceSnapshot(
            root=str(tmp_path),
            branch="phase2/coding-agent",
            head="abc123",
            status_porcelain="",
            tracked_modifications=(),
            untracked_files=(),
        ),
        base_repository_state="state",
        repository_files=(),
        excerpts=(),
        preexisting_fingerprints={},
    )
    agent = ModelCodingAgent(provider, MLX_UAT_MODEL)

    await agent.plan("inspect", context)

    assert provider.models == [MLX_UAT_MODEL]


async def test_unavailable_mlx_fails_before_a_coding_session_begins(monkeypatch) -> None:
    import joist_llm.endpoints.agent as agent_endpoint

    class Runtime:
        started = False

        async def start_coding(self, *args, **kwargs):
            self.started = True
            raise AssertionError("coding session must not start")

    runtime = Runtime()

    async def fail_preflight(*args, **kwargs):
        raise ConfigurationError("MLX server does not advertise configured coding model")

    monkeypatch.setattr(agent_endpoint, "preflight_mlx_coding", fail_preflight)
    app.dependency_overrides[get_agent_runtime_dependency] = lambda: runtime
    app.dependency_overrides[require_coding_access] = lambda: None
    try:
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            response = await client.post(
                "/agent/coding/sessions",
                json={"workspace_root": "/tmp/workspace", "request": "change nothing"},
            )
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 503
    assert "does not advertise" in response.json()["detail"]
    assert runtime.started is False
