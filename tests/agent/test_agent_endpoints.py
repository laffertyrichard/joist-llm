import subprocess
from pathlib import Path

import pytest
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


def _coding_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "coding-repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True)
    (repo / "app.py").write_text("pass\n")
    subprocess.run(["git", "add", "app.py"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-qm", "initial"], cwd=repo, check=True)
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
    assert "Implementation Plan" in response.text
    assert (
        "codingSteps=['Inspect','Plan','Approval','Edit','Run','Test','Diff','Verify','Complete']"
        in response.text
    )
    assert "/agent/coding/sessions" in response.text
    assert "Terminal" in response.text and "Tests" in response.text


async def test_coding_session_http_flow_inspect_plan_approve_edit_verify(tmp_path):
    from joist_llm.agent.coding_model import (
        CodingProposal,
        CorrectionProposal,
        ProposedAction,
        ProposedEdit,
        ProposedValidation,
    )
    from joist_llm.agent.coding_models import ImplementationReview
    from joist_llm.endpoints.agent import (
        get_coding_model_id_dependency,
        require_coding_access,
    )

    class Agent:
        async def plan(self, request, context):
            return CodingProposal(
                summary="Update app value",
                intended_behavior=("app value is two",),
                actions=(
                    ProposedAction(
                        action_type="modify_file",
                        target="app.py",
                        reason="requested behavior",
                        evidence=("app.py is the implementation",),
                        expected_change="replace pass with VALUE",
                    ),
                ),
                validation=(
                    ProposedValidation(
                        name="application smoke",
                        command=("python", "app.py"),
                        purpose="execute changed module",
                    ),
                ),
                edits=(ProposedEdit(target="app.py", kind="write_file", content="VALUE = 2\n"),),
            )

        async def correct(self, request, failure, allowed_files, cycle):
            return CorrectionProposal(diagnosis="not correctable", cannot_correct=True)

        async def review(self, request, intended_behavior, unified_diff, validation_summary):
            return ImplementationReview(
                requested_behavior=("✓ app value is two",),
                scope_checks=("✓ app.py only",),
                quality_checks=("✓ compiles",),
                passed=True,
            )

    repo = _coding_repo(tmp_path)
    runtime = AgentRuntime(
        cache_root=tmp_path / "hub", state_root=tmp_path / "state", coding_agent=Agent()
    )
    app.dependency_overrides[get_agent_runtime_dependency] = lambda: runtime
    app.dependency_overrides[get_coding_model_id_dependency] = lambda: "scripted-code"
    app.dependency_overrides[require_coding_access] = lambda: None
    try:
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            planned = await client.post(
                "/agent/coding/sessions",
                json={
                    "workspace_root": str(repo),
                    "request": "Set the app value to two",
                },
            )
            assert planned.status_code == 201
            session = planned.json()
            assert session["state"] == "AWAITING_APPROVAL"
            assert (repo / "app.py").read_text() == "pass\n"
            plan = session["plan"]
            completed = await client.post(
                f"/agent/coding/sessions/{session['id']}/approve",
                json={"plan_id": plan["id"], "manifest_digest": plan["manifest_digest"]},
            )
            assert completed.status_code == 200
            body = completed.json()
            assert body["state"] == "COMPLETE", body["events"][-1]["detail"]
            assert (repo / "app.py").read_text() == "VALUE = 2\n"
            assert body["diff_review"]["passed"] is True
            events = await client.get(f"/agent/coding/sessions/{session['id']}/events")
            assert any(event["type"] == "coding_plan_approved" for event in events.json())
    finally:
        app.dependency_overrides.clear()


def test_coding_access_requires_configured_matching_token(monkeypatch):
    from types import SimpleNamespace

    from fastapi import HTTPException

    import joist_llm.main as main_module
    from joist_llm.endpoints.agent import require_coding_access

    monkeypatch.setattr(
        main_module, "get_settings", lambda: SimpleNamespace(agent_approval_token="")
    )
    with pytest.raises(HTTPException) as disabled:
        require_coding_access("")
    assert disabled.value.status_code == 503

    monkeypatch.setattr(
        main_module, "get_settings", lambda: SimpleNamespace(agent_approval_token="local-secret")
    )
    with pytest.raises(HTTPException) as denied:
        require_coding_access("wrong")
    assert denied.value.status_code == 401
    require_coding_access("local-secret")
