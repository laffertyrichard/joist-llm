import subprocess
from pathlib import Path

from httpx import ASGITransport, AsyncClient

from joist_llm.agent.models import VerificationResult
from joist_llm.agent.runtime import AgentRuntime
from joist_llm.agent.workspace import WorkspaceInspector
from joist_llm.endpoints.agent import (
    get_active_model_ids_dependency,
    get_agent_runtime_dependency,
)
from joist_llm.main import app


def _repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True)
    (repo / "app.py").write_text("pass\n")
    subprocess.run(["git", "add", "app.py"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-qm", "initial"], cwd=repo, check=True)
    (repo / "generated.log").write_text("temporary")
    return repo


class PassingVerifier:
    async def verify(self, workspace_root, *, removed_model_ids, active_model_ids):
        return VerificationResult(
            checks=(),
            model_rescan_passed=True,
            git_status=WorkspaceInspector(workspace_root).snapshot().status_porcelain,
            passed=True,
        )


async def test_cleanup_session_endpoint_runs_plan_approve_execute_slice(tmp_path):
    repo = _repo(tmp_path)
    runtime = AgentRuntime(
        cache_root=tmp_path / "hub",
        state_root=tmp_path / "state",
        verifier=PassingVerifier(),
    )
    app.dependency_overrides[get_agent_runtime_dependency] = lambda: runtime
    app.dependency_overrides[get_active_model_ids_dependency] = lambda: set()
    try:
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            planned = await client.post(
                "/agent/sessions",
                json={"workspace_root": str(repo), "request": "Clean up this repo and models"},
            )
            assert planned.status_code == 201
            session = planned.json()
            assert session["state"] == "AWAITING_APPROVAL"
            plan = session["plan"]

            executed = await client.post(
                f"/agent/sessions/{session['id']}/approve",
                json={"plan_id": plan["id"], "manifest_digest": plan["manifest_digest"]},
            )
            assert executed.status_code == 200
            assert executed.json()["state"] == "COMPLETE"

            events = await client.get(f"/agent/sessions/{session['id']}/events")
            assert events.status_code == 200
            assert any(event["type"] == "approval_requested" for event in events.json())
    finally:
        app.dependency_overrides.clear()


async def test_workspace_ui_exposes_conversation_roadmap_and_detail_drawer():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.get("/workspace")
    assert response.status_code == 200
    assert "Joist Workspace" in response.text
    assert "Roadmap" in response.text
    assert "Approve & Execute" in response.text
    assert "Changes / Diff" in response.text
