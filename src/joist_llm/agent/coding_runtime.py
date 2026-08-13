from __future__ import annotations

import asyncio
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from joist_llm.agent.coding_commands import AuthorizedCommandExecutor
from joist_llm.agent.coding_diff import CodingRepositoryGuard
from joist_llm.agent.coding_edits import AuthorizedEditor
from joist_llm.agent.coding_model import CodingAgent
from joist_llm.agent.coding_models import (
    CodingCommandResult,
    CodingPlan,
    CodingReport,
    CodingState,
    CodingVerification,
    DiffReview,
    EditOperation,
    EditResult,
    ImplementationReview,
    ValidationCommand,
    canonical_digest,
)
from joist_llm.agent.coding_plan import CodingPlanBuilder
from joist_llm.agent.coding_workspace import (
    CodingWorkspaceContext,
    CodingWorkspaceIntelligence,
    FileExcerpt,
)
from joist_llm.agent.models import AgentEvent
from joist_llm.agent.policy import ApprovalLedger
from joist_llm.agent.workspace import WorkspaceInspector


class CodingSession(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    workflow: str = "coding"
    id: str
    created_at: datetime
    request: str
    workspace_root: str
    active_model_id: str
    state: CodingState = "IDLE"
    context: CodingWorkspaceContext | None = None
    plan: CodingPlan | None = None
    pending_edits: tuple[EditOperation, ...] = ()
    events: list[AgentEvent] = Field(default_factory=list)
    edit_results: list[EditResult] = Field(default_factory=list)
    command_results: list[CodingCommandResult] = Field(default_factory=list)
    target_fingerprints: dict[str, str] = Field(default_factory=dict)
    target_preimages: dict[str, str | None] = Field(default_factory=dict)
    correction_cycles: int = 0
    diff_review: DiffReview | None = None
    implementation_review: ImplementationReview | None = None
    verification: CodingVerification | None = None
    report: CodingReport | None = None


class CodingWorkflow:
    """The coding workflow client of Joist's shared event/store/tool infrastructure."""

    def __init__(
        self,
        *,
        store: Any,
        agent: CodingAgent,
        max_correction_cycles: int = 3,
        command_executor_factory: Callable[[Path], AuthorizedCommandExecutor] | None = None,
    ) -> None:
        self.store = store
        self.agent = agent
        self.max_correction_cycles = max_correction_cycles
        self.command_executor_factory = command_executor_factory or AuthorizedCommandExecutor
        self.plan_builder = CodingPlanBuilder(self.command_executor_factory)
        self.repository_guard = CodingRepositoryGuard()
        self._session_locks: dict[str, asyncio.Lock] = {}

    async def start(
        self, workspace_root: str | Path, request: str, *, active_model_id: str
    ) -> CodingSession:
        root = Path(workspace_root).expanduser().resolve()
        session = CodingSession(
            id=f"coding-session-{uuid4().hex}",
            created_at=datetime.now(UTC),
            request=request,
            workspace_root=str(root),
            active_model_id=active_model_id,
        )
        self.store.save(session)
        self._emit(session, "session_started", "Coding session started")
        session.state = "INSPECTING"
        self._emit(
            session,
            "checkpoint_started",
            "Inspecting workspace and relevant code",
            checkpoint="Inspect",
        )
        intelligence = CodingWorkspaceIntelligence(root)
        session.context = intelligence.inspect(request)
        self._emit(
            session,
            "workspace_inspected",
            "Workspace, Git state, relevant code, and tests inspected",
            checkpoint="Inspect",
            detail={
                "branch": session.context.snapshot.branch,
                "head": session.context.snapshot.head,
                "files_considered": len(session.context.repository_files),
                "files_read": len(session.context.excerpts),
                "preexisting_changes": len(session.context.preexisting_fingerprints),
            },
        )
        self._emit(session, "checkpoint_completed", "Inspection complete", checkpoint="Inspect")

        session.state = "PLANNING"
        self._emit(session, "checkpoint_started", "Building exact coding plan", checkpoint="Plan")
        proposal = await self.agent.plan(request, session.context)
        session.plan, session.pending_edits = self.plan_builder.materialize_plan(
            root, session.context, proposal
        )
        session.target_fingerprints = {
            action.action_id: action.fingerprint for action in session.plan.actions
        }
        session.target_preimages = {
            action.action_id: (
                Path(action.target).read_text()
                if Path(action.target).is_file() and not Path(action.target).is_symlink()
                else None
            )
            for action in session.plan.actions
        }
        self._emit(
            session,
            "coding_plan_created",
            "Exact coding plan created",
            checkpoint="Plan",
            detail={
                "plan_id": session.plan.id,
                "manifest_digest": session.plan.manifest_digest,
                "actions": len(session.plan.actions),
                "validation": len(session.plan.validation),
                "preexisting_targets": [
                    self._relative(root, action.target)
                    for action in session.plan.actions
                    if action.allow_preexisting_user_change
                ],
            },
        )
        self._emit(session, "checkpoint_completed", "Coding plan ready", checkpoint="Plan")
        session.state = "AWAITING_APPROVAL"
        self._emit(
            session,
            "approval_requested",
            "Approval required before the first filesystem modification",
            checkpoint="Approval",
            detail={"plan_id": session.plan.id, "manifest_digest": session.plan.manifest_digest},
        )
        return session

    def reject(self, session_id: str, *, plan_id: str, manifest_digest: str) -> CodingSession:
        session = self.get(session_id)
        if session.state != "AWAITING_APPROVAL" or session.plan is None:
            raise RuntimeError("coding session is not waiting for approval")
        if session.plan.id != plan_id or session.plan.manifest_digest != manifest_digest:
            raise RuntimeError("rejection does not match current coding plan")
        session.state = "REJECTED"
        self._emit(session, "coding_plan_rejected", "Coding plan rejected", checkpoint="Approval")
        return session

    async def approve_and_execute(
        self, session_id: str, *, plan_id: str, manifest_digest: str
    ) -> CodingSession:
        lock = self._session_locks.setdefault(session_id, asyncio.Lock())
        async with lock:
            return await self._approve_and_execute_unlocked(
                session_id, plan_id=plan_id, manifest_digest=manifest_digest
            )

    async def _approve_and_execute_unlocked(
        self, session_id: str, *, plan_id: str, manifest_digest: str
    ) -> CodingSession:
        session = self.get(session_id)
        if session.state != "AWAITING_APPROVAL" or session.plan is None or session.context is None:
            raise RuntimeError("coding session is not waiting for approval")
        ledger = ApprovalLedger()
        ledger.approve(session.plan, plan_id=plan_id, manifest_digest=manifest_digest)
        self._emit(
            session, "coding_plan_approved", "Exact coding plan approved", checkpoint="Approval"
        )
        self._emit(session, "checkpoint_completed", "Approval recorded", checkpoint="Approval")
        try:
            await self._execute(session, ledger)
        except Exception as exc:  # noqa: BLE001 - workflow failure boundary
            self._record_failure_diff(session)
            session.state = "FAILED"
            self._emit(
                session,
                "session_failed",
                "Coding workflow stopped safely",
                detail={"error": str(exc), "correction_cycles": session.correction_cycles},
            )
        return session

    def reconcile_failed_sessions(self) -> None:
        for session in self.list():
            if (
                session.state == "FAILED"
                and session.plan is not None
                and session.context is not None
                and session.target_preimages
                and session.diff_review is None
            ):
                self._record_failure_diff(session)

    def _record_failure_diff(self, session: CodingSession) -> None:
        if session.plan is None or session.context is None or not session.target_preimages:
            return
        try:
            session.diff_review = self.repository_guard.review_diff(session)
        except Exception as diff_error:  # noqa: BLE001 - reconciliation must fail closed
            self._emit(
                session,
                "diff_failed",
                "Failed session changes could not be fully reconciled",
                checkpoint="Diff",
                detail={"error": str(diff_error)},
            )
            return
        self._emit(
            session,
            "diff_generated",
            "Current workspace diff captured after failure",
            checkpoint="Diff",
            detail={
                "changed_files": session.diff_review.changed_files,
                "unexpected_files": session.diff_review.unexpected_files,
                "passed": False,
            },
        )

    def get(self, session_id: str) -> CodingSession:
        return self.store.load(session_id)

    def list(self) -> list[CodingSession]:
        return self.store.list()

    async def _execute(self, session: CodingSession, ledger: ApprovalLedger) -> None:
        assert session.plan is not None and session.context is not None
        root = Path(session.workspace_root)
        pending_digest = canonical_digest(
            [operation.model_dump(mode="json") for operation in session.pending_edits]
        )
        if pending_digest != session.plan.initial_edit_digest:
            raise RuntimeError("approved initial edit payload changed after planning")
        self.repository_guard.assert_repository_state(session, allow_agent_changes=False)
        editor = AuthorizedEditor(root, session.context.snapshot)
        session.state = "EDITING"
        self._emit(session, "edit_started", "Applying authorized edits", checkpoint="Edit")
        await self._apply_edits(session, ledger, editor, session.pending_edits)
        self._emit(session, "edit_completed", "Authorized edits applied", checkpoint="Edit")
        self._emit(session, "checkpoint_completed", "Editing complete", checkpoint="Edit")

        focused_passed = await self._run_validation(session, ledger, phase="focused")
        while not focused_passed and session.correction_cycles < self.max_correction_cycles:
            session.correction_cycles += 1
            cycle = session.correction_cycles
            self._emit(
                session,
                "correction_cycle_started",
                f"Correction cycle {cycle} started",
                checkpoint="Test",
                detail={"cycle": cycle, "maximum": self.max_correction_cycles},
            )
            failure = self._failure_text(session)
            correction = await self.agent.correct(
                session.request,
                failure,
                self._allowed_file_excerpts(session),
                cycle,
            )
            if correction.cannot_correct or not correction.edits:
                raise RuntimeError(
                    f"validation failed and correction cycle {cycle} could not continue"
                )
            operations = self.plan_builder.materialize_edits(root, session.plan, correction.edits)
            session.state = "EDITING"
            await self._apply_edits(session, ledger, editor, operations)
            self._emit(
                session,
                "correction_cycle_completed",
                f"Correction cycle {cycle} edits applied",
                checkpoint="Test",
                detail={"cycle": cycle, "edits": len(operations)},
            )
            focused_passed = await self._run_validation(session, ledger, phase="focused")
        if not focused_passed:
            raise RuntimeError(
                f"implementation could not be verified within {self.max_correction_cycles} correction cycles"
            )

        session.state = "DIFF_REVIEW"
        self._emit(
            session,
            "diff_review_started",
            "Generating and reviewing implementation diff",
            checkpoint="Diff",
        )
        session.diff_review = self.repository_guard.review_diff(session)
        self._emit(
            session,
            "diff_generated",
            "Implementation diff generated",
            checkpoint="Diff",
            detail={
                "changed_files": session.diff_review.changed_files,
                "unexpected_files": session.diff_review.unexpected_files,
            },
        )
        if not session.diff_review.passed:
            self._emit(
                session, "checkpoint_failed", "Unexpected diff scope detected", checkpoint="Diff"
            )
            raise RuntimeError(
                "unexpected files appeared in diff: "
                + ", ".join(session.diff_review.unexpected_files)
            )
        session.implementation_review = await self.agent.review(
            session.request,
            session.plan.intended_behavior,
            session.diff_review.unified_diff,
            self._validation_summary(session, phase="focused"),
        )
        if not session.implementation_review.passed:
            raise RuntimeError("implementation self-review did not pass")
        self._emit(
            session,
            "diff_review_completed",
            "Diff matches approved intent and file scope",
            checkpoint="Diff",
            detail=session.implementation_review.model_dump(mode="json"),
        )
        self._emit(session, "checkpoint_completed", "Diff review complete", checkpoint="Diff")

        session.state = "VERIFYING"
        self._emit(
            session,
            "verification_started",
            "Running final approved verification",
            checkpoint="Verify",
        )
        final_passed = await self._run_validation(session, ledger, phase="final")
        final_diff = self.repository_guard.review_diff(session)
        session.diff_review = final_diff
        session.verification = CodingVerification(
            checks=tuple(result for result in session.command_results if result.phase == "final"),
            diff_scope_passed=final_diff.passed,
            passed=final_passed and final_diff.passed,
        )
        if not session.verification.passed:
            self._emit(
                session, "checkpoint_failed", "Final verification failed", checkpoint="Verify"
            )
            raise RuntimeError("final verification failed; completion is not allowed")
        self._emit(
            session, "verification_completed", "Final verification passed", checkpoint="Verify"
        )
        self._emit(session, "checkpoint_completed", "Verification complete", checkpoint="Verify")
        session.report = self._build_report(session)
        session.state = "COMPLETE"
        self._emit(session, "session_completed", "Implementation complete", checkpoint="Complete")
        self._emit(
            session, "checkpoint_completed", "Completion report ready", checkpoint="Complete"
        )

    async def _apply_edits(
        self,
        session: CodingSession,
        ledger: ApprovalLedger,
        editor: AuthorizedEditor,
        operations: tuple[EditOperation, ...],
    ) -> None:
        assert session.plan is not None
        for operation in operations:
            expected = session.target_fingerprints.get(operation.action_id)
            if expected is None:
                raise RuntimeError(f"edit {operation.operation_id} requested unapproved action")
            result = editor.apply(session.plan, ledger, operation, expected_fingerprint=expected)
            session.edit_results.append(result)
            session.target_fingerprints[operation.action_id] = result.after_fingerprint
            self._emit(
                session,
                "edit_completed",
                f"Edited {self._relative(Path(session.workspace_root), result.target)}",
                checkpoint="Edit",
                detail=result.model_dump(mode="json"),
            )

    async def _run_validation(
        self, session: CodingSession, ledger: ApprovalLedger, *, phase: str
    ) -> bool:
        assert session.plan is not None
        root = Path(session.workspace_root)
        executor = self.command_executor_factory(root)
        non_tests = [item for item in session.plan.validation if not self._is_test(item)]
        tests = [item for item in session.plan.validation if self._is_test(item)]
        session.state = "RUNNING"
        self._emit(session, "command_started", f"Running {phase} commands", checkpoint="Run")
        run_passed = await self._run_commands(session, ledger, executor, non_tests, phase)
        self._emit(
            session,
            "checkpoint_completed" if run_passed else "checkpoint_failed",
            "Run commands passed" if run_passed else "Run command failed",
            checkpoint="Run",
        )
        session.state = "TESTING"
        self._emit(session, "test_started", f"Running {phase} tests", checkpoint="Test")
        test_passed = await self._run_commands(session, ledger, executor, tests, phase)
        self._emit(
            session,
            "checkpoint_completed" if test_passed else "checkpoint_failed",
            "Tests passed" if test_passed else "Tests failed",
            checkpoint="Test",
        )
        return run_passed and test_passed and bool(session.plan.validation)

    async def _run_commands(
        self,
        session: CodingSession,
        ledger: ApprovalLedger,
        executor: AuthorizedCommandExecutor,
        commands: list[ValidationCommand],
        phase: str,
    ) -> bool:
        passed = True
        for command in commands:
            self.repository_guard.assert_repository_state(session, allow_agent_changes=True)
            result = await executor.run(session.plan, ledger, command)  # type: ignore[arg-type]
            record = CodingCommandResult(
                name=command.name,
                command=command.command,
                purpose=command.purpose,
                exit_code=result.exit_code,
                passed=result.exit_code == 0 and not result.timed_out,
                stdout=result.stdout[-20_000:],
                stderr=result.stderr[-20_000:],
                timed_out=result.timed_out,
                phase=phase,  # type: ignore[arg-type]
                correction_cycle=session.correction_cycles,
            )
            session.command_results.append(record)
            passed = passed and record.passed
            self._emit(
                session,
                "test_completed"
                if record.passed and self._is_test(command)
                else "test_failed"
                if self._is_test(command)
                else "command_completed"
                if record.passed
                else "command_failed",
                f"{command.name}: {'passed' if record.passed else 'failed'}",
                checkpoint="Test" if self._is_test(command) else "Run",
                detail=record.model_dump(mode="json"),
            )
            if not record.passed:
                break
        return passed

    def _allowed_file_excerpts(self, session: CodingSession) -> tuple[FileExcerpt, ...]:
        assert session.plan is not None
        root = Path(session.workspace_root)
        excerpts: list[FileExcerpt] = []
        for action in session.plan.actions:
            path = Path(action.target)
            if path.exists() and path.is_file() and not path.is_symlink():
                text = path.read_text(errors="replace")
                excerpts.append(
                    FileExcerpt(
                        path=str(path.relative_to(root)),
                        content=text[:20_000],
                        truncated=len(text) > 20_000,
                    )
                )
        return tuple(excerpts)

    def _failure_text(self, session: CodingSession) -> str:
        failed = next(
            (item for item in reversed(session.command_results) if not item.passed), None
        )
        if failed is None:
            return "validation failed without command output"
        return (
            f"$ {' '.join(failed.command)}\nexit={failed.exit_code}\n"
            f"{failed.stdout}\n{failed.stderr}"
        )

    def _build_report(self, session: CodingSession) -> CodingReport:
        assert session.diff_review is not None and session.context is not None
        status = WorkspaceInspector(session.workspace_root).snapshot().status_porcelain
        return CodingReport(
            task=session.request,
            modified_files=tuple(
                path
                for path in session.diff_review.changed_files
                if path not in session.diff_review.created_files
                and path not in session.diff_review.deleted_files
            ),
            created_files=session.diff_review.created_files,
            deleted_files=session.diff_review.deleted_files,
            validation_summary=self._validation_summary(session, phase="final"),
            preexisting_changes=tuple(sorted(session.context.preexisting_fingerprints)),
            final_git_status=status,
            concerns=session.implementation_review.concerns
            if session.implementation_review
            else (),
        )

    @staticmethod
    def _validation_summary(session: CodingSession, *, phase: str) -> tuple[str, ...]:
        return tuple(
            f"{item.name}: {'pass' if item.passed else 'fail'}"
            for item in session.command_results
            if item.phase == phase
        )

    @staticmethod
    def _is_test(command: ValidationCommand) -> bool:
        text = f"{command.name} {command.purpose} {' '.join(command.command)}".casefold()
        return "test" in text or "pytest" in text

    @staticmethod
    def _relative(root: Path, target: str) -> str:
        return str(Path(target).relative_to(root))

    def _emit(
        self,
        session: CodingSession,
        event_type: str,
        summary: str,
        *,
        checkpoint: str | None = None,
        detail: dict | None = None,
    ) -> None:
        session.events.append(
            AgentEvent(
                sequence=len(session.events) + 1,
                type=event_type,
                checkpoint=checkpoint,
                summary=summary,
                detail=detail or {},
            )
        )
        self.store.save(session)
