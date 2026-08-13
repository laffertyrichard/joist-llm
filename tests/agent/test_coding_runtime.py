import subprocess
from datetime import UTC
from pathlib import Path

from joist_llm.agent.coding_commands import AuthorizedCommandExecutor
from joist_llm.agent.coding_model import (
    CodingProposal,
    CorrectionProposal,
    ProposedAction,
    ProposedEdit,
    ProposedValidation,
)
from joist_llm.agent.coding_models import ImplementationReview
from joist_llm.agent.runtime import AgentRuntime
from joist_llm.agent.tools import CommandResult


def _git(repo: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)


def _repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "config", "user.name", "Test")
    (repo / "app.py").write_text("VALUE = 1\n")
    _git(repo, "add", "app.py")
    _git(repo, "commit", "-qm", "initial")
    return repo


class ScriptedAgent:
    def __init__(self, proposal, corrections=()):
        self.proposal = proposal
        self.corrections = list(corrections)

    async def plan(self, request, context):
        return self.proposal

    async def correct(self, request, failure, allowed_files, cycle):
        if self.corrections:
            return self.corrections.pop(0)
        return CorrectionProposal(diagnosis="no safe correction", cannot_correct=True)

    async def review(self, request, intended_behavior, unified_diff, validation_summary):
        return ImplementationReview(
            requested_behavior=tuple(f"✓ {item}" for item in intended_behavior),
            scope_checks=("✓ only approved files changed",),
            quality_checks=("✓ no debug code",),
            passed=True,
        )


class SequenceRunner:
    def __init__(self, repo: Path, exits, *, side_effect=None):
        self.repo = repo
        self.exits = list(exits)
        self.side_effect = side_effect
        self.calls = 0

    async def run(self, argv, *, cwd, timeout=300, env=None, inherit_env=True):
        self.calls += 1
        if self.side_effect:
            self.side_effect(self.calls)
        code = self.exits.pop(0) if self.exits else 0
        return CommandResult(
            tuple(argv), code, "ok\n" if code == 0 else "", "failure\n" if code else ""
        )


def _proposal(*, edit_to="2"):
    return CodingProposal(
        summary="Update the bounded value",
        intended_behavior=("value is updated",),
        actions=(
            ProposedAction(
                action_type="modify_file",
                target="app.py",
                reason="implements request",
                evidence=("app.py defines VALUE",),
                expected_change="change VALUE",
            ),
        ),
        validation=(
            ProposedValidation(
                name="focused tests",
                command=("pytest", "-q", "tests/test_app.py"),
                purpose="test value",
            ),
        ),
        edits=(
            ProposedEdit(
                target="app.py",
                kind="replace_text",
                old_text="VALUE = 1",
                new_text=f"VALUE = {edit_to}",
            ),
        ),
    )


def _runtime(tmp_path, agent, runner, *, max_cycles=3):
    return AgentRuntime(
        cache_root=tmp_path / "hub",
        state_root=tmp_path / "state",
        coding_agent=agent,
        max_correction_cycles=max_cycles,
        coding_command_executor_factory=lambda root: AuthorizedCommandExecutor(root, runner),
    )


async def test_coding_workflow_approves_edits_corrects_tests_diffs_and_completes(tmp_path):
    repo = _repo(tmp_path)
    correction = CorrectionProposal(
        diagnosis="expected final value is 3",
        edits=(
            ProposedEdit(
                target="app.py", kind="replace_text", old_text="VALUE = 2", new_text="VALUE = 3"
            ),
        ),
    )
    runner = SequenceRunner(repo, [1, 0, 0])
    runtime = _runtime(tmp_path, ScriptedAgent(_proposal(), [correction]), runner)
    session = await runtime.start_coding(repo, "Set VALUE to 3", active_model_id="local-code")
    assert session.state == "AWAITING_APPROVAL"
    assert (repo / "app.py").read_text() == "VALUE = 1\n"

    result = await runtime.approve_coding_and_execute(
        session.id, plan_id=session.plan.id, manifest_digest=session.plan.manifest_digest
    )

    assert result.state == "COMPLETE"
    assert (repo / "app.py").read_text() == "VALUE = 3\n"
    assert result.correction_cycles == 1
    assert result.diff_review and result.diff_review.passed
    assert result.verification and result.verification.passed
    assert result.report and result.report.modified_files == ("app.py",)
    assert not any(event.type == "session_failed" for event in result.events)


async def test_failed_test_cannot_expand_corrective_scope(tmp_path):
    repo = _repo(tmp_path)
    (repo / "other.py").write_text("SAFE = True\n")
    _git(repo, "add", "other.py")
    _git(repo, "commit", "-qm", "other")
    correction = CorrectionProposal(
        diagnosis="try unrelated file",
        edits=(ProposedEdit(target="other.py", kind="write_file", content="SAFE = False\n"),),
    )
    runtime = _runtime(
        tmp_path, ScriptedAgent(_proposal(), [correction]), SequenceRunner(repo, [1])
    )
    session = await runtime.start_coding(repo, "change value", active_model_id="local-code")
    result = await runtime.approve_coding_and_execute(
        session.id, plan_id=session.plan.id, manifest_digest=session.plan.manifest_digest
    )
    assert result.state == "FAILED"
    assert (repo / "other.py").read_text() == "SAFE = True\n"
    assert "outside approved coding scope" in result.events[-1].detail["error"]


async def test_correction_cycles_are_bounded(tmp_path):
    repo = _repo(tmp_path)
    corrections = [
        CorrectionProposal(
            diagnosis=f"attempt {n}",
            edits=(
                ProposedEdit(
                    target="app.py",
                    kind="replace_text",
                    old_text=f"VALUE = {n + 1}",
                    new_text=f"VALUE = {n + 2}",
                ),
            ),
        )
        for n in range(1, 4)
    ]
    runtime = _runtime(
        tmp_path,
        ScriptedAgent(_proposal(), corrections),
        SequenceRunner(repo, [1, 1, 1]),
        max_cycles=2,
    )
    session = await runtime.start_coding(repo, "change value", active_model_id="local-code")
    result = await runtime.approve_coding_and_execute(
        session.id, plan_id=session.plan.id, manifest_digest=session.plan.manifest_digest
    )
    assert result.state == "FAILED"
    assert result.correction_cycles == 2
    assert result.diff_review is not None
    assert "app.py" in result.diff_review.changed_files
    assert result.diff_review.unified_diff
    assert not any(event.type == "session_completed" for event in result.events)


async def test_unexpected_diff_scope_fails_closed(tmp_path):
    repo = _repo(tmp_path)

    def mutate(call):
        if call == 1:
            (repo / "surprise.py").write_text("generated\n")

    runtime = _runtime(
        tmp_path, ScriptedAgent(_proposal()), SequenceRunner(repo, [0], side_effect=mutate)
    )
    session = await runtime.start_coding(repo, "change value", active_model_id="local-code")
    result = await runtime.approve_coding_and_execute(
        session.id, plan_id=session.plan.id, manifest_digest=session.plan.manifest_digest
    )
    assert result.state == "FAILED"
    assert result.diff_review and result.diff_review.unexpected_files == ("surprise.py",)


async def test_final_verification_failure_prevents_complete(tmp_path):
    repo = _repo(tmp_path)
    runtime = _runtime(tmp_path, ScriptedAgent(_proposal()), SequenceRunner(repo, [0, 1]))
    session = await runtime.start_coding(repo, "change value", active_model_id="local-code")
    result = await runtime.approve_coding_and_execute(
        session.id, plan_id=session.plan.id, manifest_digest=session.plan.manifest_digest
    )
    assert result.state == "FAILED"
    assert result.verification and not result.verification.passed
    assert not any(event.type == "session_completed" for event in result.events)


def test_interrupted_coding_session_recovers_failed_without_replaying_edit(tmp_path):
    repo = _repo(tmp_path)
    runner = SequenceRunner(repo, [0])
    runtime = _runtime(tmp_path, ScriptedAgent(_proposal()), runner)
    # Persist a minimal session through the workflow store to simulate a process dying mid-edit.
    from datetime import datetime

    from joist_llm.agent.coding_runtime import CodingSession

    session = CodingSession(
        id="coding-session-interrupted",
        created_at=datetime.now(UTC),
        request="x",
        workspace_root=str(repo),
        active_model_id="local",
        state="EDITING",
    )
    runtime.coding.store.save(session)
    restarted = _runtime(tmp_path, ScriptedAgent(_proposal()), runner)
    recovered = restarted.get_coding(session.id)
    assert recovered.state == "FAILED"
    assert "interrupted" in recovered.events[-1].summary.lower()
    assert (repo / "app.py").read_text() == "VALUE = 1\n"


async def test_new_ignored_artifact_from_validation_fails_diff_scope(tmp_path):
    repo = _repo(tmp_path)
    (repo / ".gitignore").write_text("generated-cache/\n")
    _git(repo, "add", ".gitignore")
    _git(repo, "commit", "-qm", "ignore cache")

    def mutate(_call):
        generated = repo / "generated-cache"
        generated.mkdir(exist_ok=True)
        (generated / "output.bin").write_bytes(b"generated")

    runtime = _runtime(
        tmp_path,
        ScriptedAgent(_proposal()),
        SequenceRunner(repo, [0], side_effect=mutate),
    )
    session = await runtime.start_coding(repo, "change value", active_model_id="local-code")
    result = await runtime.approve_coding_and_execute(
        session.id,
        plan_id=session.plan.id,
        manifest_digest=session.plan.manifest_digest,
    )

    assert result.state == "FAILED"
    assert result.diff_review
    assert result.diff_review.unexpected_files == ("generated-cache/",)


async def test_resolved_symlink_cannot_turn_safe_name_into_secret_target(tmp_path):
    repo = _repo(tmp_path)
    secret = repo / ".env.local"
    secret.write_text("TOKEN=protected\n")
    (repo / "public.py").symlink_to(secret)
    proposal = CodingProposal(
        summary="unsafe",
        intended_behavior=("unsafe",),
        actions=(
            ProposedAction(
                action_type="modify_file",
                target="public.py",
                reason="unsafe alias",
                expected_change="must be rejected",
                allow_preexisting_user_change=True,
            ),
        ),
        validation=(
            ProposedValidation(
                name="focused tests",
                command=("pytest", "-q", "tests/test_app.py"),
                purpose="test",
            ),
        ),
        edits=(ProposedEdit(target="public.py", kind="write_file", content="TOKEN=owned\n"),),
    )
    runtime = _runtime(tmp_path, ScriptedAgent(proposal), SequenceRunner(repo, [0]))

    import pytest

    with pytest.raises(ValueError, match="safe workspace scope"):
        await runtime.start_coding(repo, "change public", active_model_id="local-code")
    assert secret.read_text() == "TOKEN=protected\n"


async def test_approved_initial_edit_payload_digest_rejects_tampering(tmp_path):
    repo = _repo(tmp_path)
    runtime = _runtime(
        tmp_path,
        ScriptedAgent(_proposal()),
        SequenceRunner(repo, [0]),
    )
    session = await runtime.start_coding(repo, "change value", active_model_id="local-code")
    original = session.pending_edits[0]
    session.pending_edits = (original.model_copy(update={"new_text": "VALUE = 999"}),)
    runtime.coding.store.save(session)

    result = await runtime.approve_coding_and_execute(
        session.id,
        plan_id=session.plan.id,
        manifest_digest=session.plan.manifest_digest,
    )

    assert result.state == "FAILED"
    assert "edit payload changed" in result.events[-1].detail["error"]
    assert (repo / "app.py").read_text() == "VALUE = 1\n"


def test_session_store_uses_private_directory_and_file_permissions(tmp_path):
    import stat
    from datetime import datetime

    from joist_llm.agent.coding_runtime import CodingSession
    from joist_llm.agent.runtime import SessionStore

    store = SessionStore(tmp_path / "private-state", CodingSession)
    session = CodingSession(
        id="coding-session-private",
        created_at=datetime.now(UTC),
        request="x",
        workspace_root=str(tmp_path),
        active_model_id="local",
    )
    store.save(session)

    directory_mode = stat.S_IMODE(store.root.stat().st_mode)
    file_mode = stat.S_IMODE((store.root / f"{session.id}.json").stat().st_mode)
    assert directory_mode == 0o700
    assert file_mode == 0o600


async def test_repository_head_drift_stops_before_first_edit(tmp_path):
    repo = _repo(tmp_path)
    (repo / "support.py").write_text("SUPPORT = 1\n")
    _git(repo, "add", "support.py")
    _git(repo, "commit", "-qm", "support")
    runtime = _runtime(
        tmp_path,
        ScriptedAgent(_proposal()),
        SequenceRunner(repo, [0]),
    )
    session = await runtime.start_coding(repo, "change value", active_model_id="local-code")
    (repo / "support.py").write_text("SUPPORT = 2\n")
    _git(repo, "add", "support.py")
    _git(repo, "commit", "-qm", "concurrent user commit")

    result = await runtime.approve_coding_and_execute(
        session.id,
        plan_id=session.plan.id,
        manifest_digest=session.plan.manifest_digest,
    )

    assert result.state == "FAILED"
    assert "head:" in result.events[-1].detail["error"]
    assert (repo / "app.py").read_text() == "VALUE = 1\n"


async def test_validation_cannot_hide_mutation_of_preexisting_secret_like_file(tmp_path):
    repo = _repo(tmp_path)
    secret = repo / ".env.local"
    secret.write_text("TOKEN=user-value\n")

    def mutate(_call):
        secret.write_text("TOKEN=changed-by-command\n")

    runtime = _runtime(
        tmp_path,
        ScriptedAgent(_proposal()),
        SequenceRunner(repo, [0], side_effect=mutate),
    )
    session = await runtime.start_coding(repo, "change value", active_model_id="local-code")
    result = await runtime.approve_coding_and_execute(
        session.id,
        plan_id=session.plan.id,
        manifest_digest=session.plan.manifest_digest,
    )

    assert result.state == "FAILED"
    assert result.diff_review
    assert ".env.local" in result.diff_review.unexpected_files


def test_session_store_rejects_path_traversal_session_id(tmp_path):
    import pytest

    from joist_llm.agent.coding_runtime import CodingSession
    from joist_llm.agent.runtime import SessionStore

    store = SessionStore(tmp_path / "state", CodingSession)
    with pytest.raises(KeyError, match="invalid"):
        store.load("../../outside")


async def test_runtime_rejects_coding_workspace_outside_configured_roots(tmp_path):
    import pytest

    allowed = tmp_path / "allowed"
    allowed.mkdir()
    outside = _repo(tmp_path)
    runtime = AgentRuntime(
        cache_root=tmp_path / "hub",
        state_root=tmp_path / "state",
        coding_agent=ScriptedAgent(_proposal()),
        coding_workspace_roots={allowed},
    )

    with pytest.raises(PermissionError, match="outside configured allowed roots"):
        await runtime.start_coding(outside, "change value", active_model_id="local-code")
