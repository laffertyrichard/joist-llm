import subprocess
from pathlib import Path

import pytest

from joist_llm.agent.model_cache import ModelCache
from joist_llm.agent.models import CleanupAction, VerificationResult
from joist_llm.agent.runtime import AgentRuntime, ExactActionExecutor
from joist_llm.agent.workspace import WorkspaceInspector, fingerprint_path


def _git(repo: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)


def _repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "config", "user.name", "Test")
    (repo / "app.py").write_text("print('ok')\n")
    _git(repo, "add", "app.py")
    _git(repo, "commit", "-qm", "initial")
    return repo


class PassingVerifier:
    async def verify(self, workspace_root, *, removed_model_ids, active_model_ids):
        return VerificationResult(
            checks=(),
            model_rescan_passed=True,
            git_status=WorkspaceInspector(workspace_root).snapshot().status_porcelain,
            passed=True,
        )


class FailingVerifier:
    async def verify(self, workspace_root, *, removed_model_ids, active_model_ids):
        return VerificationResult(
            checks=(), model_rescan_passed=False, git_status="", passed=False
        )


async def test_approved_action_executes_and_workflow_records_verification(tmp_path):
    repo = _repo(tmp_path)
    artifact = repo / "generated.log"
    artifact.write_text("delete me")
    runtime = AgentRuntime(
        cache_root=tmp_path / "hub",
        state_root=tmp_path / "state",
        verifier=PassingVerifier(),
    )
    session = runtime.start(repo, "Clean up this repo and my local models", active_model_ids=set())
    assert session.state == "AWAITING_APPROVAL"
    assert session.plan is not None and len(session.plan.actions) == 1

    completed = await runtime.approve_and_execute(
        session.id,
        plan_id=session.plan.id,
        manifest_digest=session.plan.manifest_digest,
    )

    assert not artifact.exists()
    assert completed.state == "COMPLETE"
    assert completed.verification is not None
    assert completed.report is not None and completed.report.repository_files_removed == 1
    checkpoint_events = [event.checkpoint for event in completed.events if event.type == "checkpoint_completed"]
    assert checkpoint_events == [
        "Inspect", "Analyze", "Build Plan", "Approval", "Execute", "Verify", "Complete"
    ]


def test_preexisting_tracked_modification_cannot_be_deleted(tmp_path):
    repo = _repo(tmp_path)
    tracked = repo / "app.py"
    tracked.write_text("user work\n")
    snapshot = WorkspaceInspector(repo).snapshot()
    action = CleanupAction.create(
        domain="repository",
        action_type="remove_file",
        target=tracked,
        reason="unsafe test",
        evidence=("candidate",),
        risk="high",
        reversible=False,
        fingerprint=fingerprint_path(tracked),
    )
    executor = ExactActionExecutor(repo, snapshot, ModelCache(tmp_path / "hub"))

    with pytest.raises(RuntimeError, match="pre-existing tracked user change"):
        executor.execute(action)
    assert tracked.read_text() == "user work\n"


async def test_failed_verification_does_not_mark_workflow_complete(tmp_path):
    repo = _repo(tmp_path)
    runtime = AgentRuntime(
        cache_root=tmp_path / "hub",
        state_root=tmp_path / "state",
        verifier=FailingVerifier(),
    )
    session = runtime.start(repo, "Clean up", active_model_ids=set())
    assert session.plan is not None

    result = await runtime.approve_and_execute(
        session.id,
        plan_id=session.plan.id,
        manifest_digest=session.plan.manifest_digest,
    )

    assert result.state == "FAILED"
    assert result.verification is not None
    assert not any(event.type == "session_completed" for event in result.events)


async def test_target_drift_fails_execution_without_false_completion(tmp_path):
    repo = _repo(tmp_path)
    artifact = repo / "generated.log"
    artifact.write_text("planned")
    runtime = AgentRuntime(
        cache_root=tmp_path / "hub",
        state_root=tmp_path / "state",
        verifier=PassingVerifier(),
    )
    session = runtime.start(repo, "Clean up", active_model_ids=set())
    assert session.plan is not None
    artifact.write_text("changed after planning")

    result = await runtime.approve_and_execute(
        session.id,
        plan_id=session.plan.id,
        manifest_digest=session.plan.manifest_digest,
    )

    assert result.state == "FAILED"
    assert artifact.exists()
    assert result.action_results[0].success is False
    assert "changed since plan" in result.action_results[0].message
    assert result.verification is not None


async def test_approved_partial_model_cache_removal_uses_cache_adapter(tmp_path):
    repo = _repo(tmp_path)
    cache_root = tmp_path / "hub"
    partial = cache_root / "models--mlx-community--half-model" / "blobs"
    partial.mkdir(parents=True)
    (partial / "weights.incomplete").write_bytes(b"partial weights")
    runtime = AgentRuntime(
        cache_root=cache_root,
        state_root=tmp_path / "state",
        verifier=PassingVerifier(),
    )
    session = runtime.start(repo, "Clean up local models", active_model_ids=set())
    assert session.plan is not None
    model_actions = [a for a in session.plan.actions if a.domain == "model_cache"]
    assert len(model_actions) == 1

    result = await runtime.approve_and_execute(
        session.id,
        plan_id=session.plan.id,
        manifest_digest=session.plan.manifest_digest,
    )

    assert result.state == "COMPLETE"
    assert not (cache_root / "models--mlx-community--half-model").exists()
    assert result.report is not None and result.report.model_caches_removed == 1


def test_new_runtime_marks_interrupted_execution_failed(tmp_path):
    repo = _repo(tmp_path)
    state_root = tmp_path / "state"
    runtime = AgentRuntime(
        cache_root=tmp_path / "hub", state_root=state_root, verifier=PassingVerifier()
    )
    session = runtime.start(repo, "Clean up", active_model_ids=set())
    session.state = "EXECUTING"
    runtime.store.save(session)

    restarted = AgentRuntime(
        cache_root=tmp_path / "hub", state_root=state_root, verifier=PassingVerifier()
    )
    recovered = restarted.get(session.id)

    assert recovered.state == "FAILED"
    assert recovered.events[-1].type == "session_failed"
    assert "interrupted" in recovered.events[-1].summary.lower()
