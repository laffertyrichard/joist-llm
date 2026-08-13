from __future__ import annotations

import os
import re
import shutil
import tempfile
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from joist_llm.agent.coding_commands import AuthorizedCommandExecutor
from joist_llm.agent.coding_model import CodingAgent
from joist_llm.agent.coding_runtime import CodingSession, CodingWorkflow
from joist_llm.agent.model_cache import ModelCache, ModelCacheEntry
from joist_llm.agent.models import (
    ActionResult,
    AgentEvent,
    CleanupAction,
    CleanupPlan,
    CompletionReport,
    VerificationResult,
    WorkflowState,
)
from joist_llm.agent.policy import ApprovalLedger
from joist_llm.agent.verification import ProjectVerifier, Verifier
from joist_llm.agent.workspace import WorkspaceInspector, WorkspaceSnapshot, fingerprint_path


class AgentSession(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    id: str
    created_at: datetime
    request: str
    workspace_root: str
    active_model_ids: tuple[str, ...]
    state: WorkflowState = "IDLE"
    plan: CleanupPlan | None = None
    baseline: WorkspaceSnapshot | None = None
    model_inventory: tuple[ModelCacheEntry, ...] = ()
    events: list[AgentEvent] = Field(default_factory=list)
    action_results: list[ActionResult] = Field(default_factory=list)
    verification: VerificationResult | None = None
    report: CompletionReport | None = None


class SessionStore:
    """Atomic JSON checkpoint store shared by cleanup and coding session models."""

    def __init__(self, root: str | Path, session_model: type[BaseModel] = AgentSession) -> None:
        self.root = Path(root).expanduser()
        self.session_model = session_model

    @staticmethod
    def _validate_session_id(session_id: str) -> str:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,127}", session_id):
            raise KeyError("invalid agent session ID")
        return session_id

    def save(self, session: BaseModel) -> None:
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        os.chmod(self.root, 0o700)
        session_id = self._validate_session_id(str(session.id))
        target = self.root / f"{session_id}.json"
        descriptor, temporary_name = tempfile.mkstemp(dir=self.root, prefix=".session-")
        temporary = Path(temporary_name)
        try:
            with os.fdopen(descriptor, "w") as handle:
                handle.write(session.model_dump_json(indent=2))
                handle.flush()
                os.fsync(handle.fileno())
            os.chmod(temporary, 0o600)
            os.replace(temporary, target)
            os.chmod(target, 0o600)
        finally:
            if temporary.exists():
                temporary.unlink()

    def load(self, session_id: str):
        session_id = self._validate_session_id(session_id)
        target = self.root / f"{session_id}.json"
        if not target.exists():
            raise KeyError(f"unknown agent session: {session_id}")
        return self.session_model.model_validate_json(target.read_text())

    def list(self) -> list:
        if not self.root.exists():
            return []
        sessions = [
            self.session_model.model_validate_json(path.read_text())
            for path in self.root.glob("*.json")
        ]
        return sorted(sessions, key=lambda item: item.created_at, reverse=True)

    def recover_interrupted(self, states: set[str] | None = None) -> None:
        """Fail closed after restart; mutation and verification never auto-resume."""
        interrupted_states = states or {"EXECUTING", "VERIFYING"}
        for session in self.list():
            if session.state not in interrupted_states:
                continue
            session.state = "FAILED"
            session.events.append(
                AgentEvent(
                    sequence=len(session.events) + 1,
                    type="session_failed",
                    summary="Execution was interrupted; no edits or actions were resumed",
                    detail={"recovered_from": "process_restart"},
                )
            )
            self.save(session)


class ExactActionExecutor:
    """Only side-effecting boundary; every call receives one already-authorized action."""

    def __init__(
        self,
        workspace_root: str | Path,
        baseline: WorkspaceSnapshot,
        model_cache: ModelCache,
    ) -> None:
        self.workspace_root = Path(workspace_root).resolve()
        self.baseline = baseline
        self.model_cache = model_cache

    def execute(self, action: CleanupAction) -> int:
        if action.domain == "repository":
            return self._execute_repository(action)
        if action.domain == "model_cache":
            if action.action_type != "remove_model_cache" or not action.model_id:
                raise RuntimeError("invalid model-cache action")
            return self.model_cache.remove(
                action.model_id,
                expected_fingerprint=action.fingerprint,
                allow_partial=True,
            )
        raise RuntimeError(f"unsupported cleanup domain: {action.domain}")

    def _execute_repository(self, action: CleanupAction) -> int:
        if action.action_type not in {"remove_file", "remove_directory"}:
            raise RuntimeError(f"unsupported repository action: {action.action_type}")
        target = Path(action.target)
        if not target.is_absolute():
            raise RuntimeError("repository target is not canonical")
        resolved = target.resolve()
        if resolved == self.workspace_root or not resolved.is_relative_to(self.workspace_root):
            raise RuntimeError("repository target escaped workspace root")
        relative = str(resolved.relative_to(self.workspace_root))
        if relative in self.baseline.tracked_modifications:
            raise RuntimeError(f"refusing to remove pre-existing tracked user change: {relative}")
        if target.is_symlink():
            raise RuntimeError("refusing to follow or remove a symlink")
        if fingerprint_path(target) != action.fingerprint:
            raise RuntimeError(f"repository target changed since plan: {relative}")
        if not target.exists():
            raise RuntimeError(f"repository target is absent: {relative}")
        if target.is_file() and action.action_type == "remove_file":
            size = target.stat().st_size
            target.unlink()
            return size
        if target.is_dir() and action.action_type == "remove_directory":
            from joist_llm.agent.workspace import disk_size

            size = disk_size(target)
            shutil.rmtree(target)
            return size
        raise RuntimeError("approved action type does not match target type")


class AgentRuntime:
    def __init__(
        self,
        *,
        cache_root: str | Path,
        state_root: str | Path,
        verifier: Verifier | None = None,
        coding_agent: CodingAgent | None = None,
        max_correction_cycles: int = 3,
        coding_workspace_roots: set[str | Path] | None = None,
        coding_command_executor_factory: (
            Callable[[Path], AuthorizedCommandExecutor] | None
        ) = None,
    ) -> None:
        self.cache_root = Path(cache_root).expanduser().resolve()
        state_path = Path(state_root).expanduser()
        self.store = SessionStore(state_path)
        self.verifier = verifier or ProjectVerifier(self.cache_root)
        self.coding_workspace_roots = (
            None
            if coding_workspace_roots is None
            else {Path(root).expanduser().resolve() for root in coding_workspace_roots}
        )
        self.store.recover_interrupted()
        self.coding: CodingWorkflow | None = None
        if coding_agent is not None:
            coding_store = SessionStore(state_path / "coding", CodingSession)
            coding_store.recover_interrupted(
                {"EDITING", "RUNNING", "TESTING", "DIFF_REVIEW", "VERIFYING"}
            )
            self.coding = CodingWorkflow(
                store=coding_store,
                agent=coding_agent,
                max_correction_cycles=max_correction_cycles,
                command_executor_factory=coding_command_executor_factory,
            )
            self.coding.reconcile_failed_sessions()

    def _emit(
        self,
        session: AgentSession,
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

    def start(
        self,
        workspace_root: str | Path,
        request: str,
        *,
        active_model_ids: set[str],
    ) -> AgentSession:
        session = AgentSession(
            id=f"session-{uuid4().hex}",
            created_at=datetime.now(UTC),
            request=request,
            workspace_root=str(Path(workspace_root).expanduser().resolve()),
            active_model_ids=tuple(sorted(active_model_ids)),
        )
        self.store.save(session)
        self._emit(session, "session_started", "Cleanup session started")

        session.state = "INSPECTING"
        self._emit(
            session,
            "checkpoint_started",
            "Inspecting repository and model cache",
            checkpoint="Inspect",
        )
        inspector = WorkspaceInspector(session.workspace_root)
        session.baseline = inspector.snapshot()
        model_cache = ModelCache(self.cache_root, active_model_ids=active_model_ids)
        session.model_inventory = tuple(model_cache.scan())
        self._emit(
            session,
            "tool_completed",
            "Repository scanned",
            checkpoint="Inspect",
            detail={
                "branch": session.baseline.branch,
                "tracked_modifications": len(session.baseline.tracked_modifications),
                "untracked_files": len(session.baseline.untracked_files),
            },
        )
        self._emit(
            session,
            "tool_completed",
            "Local model cache inspected",
            checkpoint="Inspect",
            detail={"models": len(session.model_inventory)},
        )
        self._emit(session, "checkpoint_completed", "Inspection complete", checkpoint="Inspect")

        session.state = "ANALYZING"
        self._emit(
            session,
            "checkpoint_started",
            "Analyzing conservative cleanup candidates",
            checkpoint="Analyze",
        )
        repository_candidates = inspector.candidates(session.baseline)
        model_candidates = [
            entry
            for entry in session.model_inventory
            if entry.classification == "REMOVE_CANDIDATE"
        ]
        self._emit(
            session,
            "checkpoint_completed",
            "Candidate analysis complete",
            checkpoint="Analyze",
            detail={
                "repository_candidates": len(repository_candidates),
                "model_candidates": len(model_candidates),
            },
        )

        session.state = "PLANNING"
        self._emit(
            session,
            "checkpoint_started",
            "Building exact cleanup manifest",
            checkpoint="Build Plan",
        )
        actions: list[CleanupAction] = []
        for candidate in repository_candidates:
            actions.append(
                CleanupAction.create(
                    domain="repository",
                    action_type="remove_directory"
                    if candidate.kind == "directory"
                    else "remove_file",
                    target=candidate.path,
                    reason=candidate.reason,
                    evidence=candidate.evidence,
                    estimated_space_recovered=candidate.size,
                    risk="low",
                    reversible=False,
                    fingerprint=candidate.fingerprint,
                )
            )
        for entry in model_candidates:
            actions.append(
                CleanupAction.create(
                    domain="model_cache",
                    action_type="remove_model_cache",
                    target=entry.path,
                    reason=entry.reason,
                    evidence=(f"cache status: {entry.status}", "no verified usable snapshot"),
                    estimated_space_recovered=entry.disk_size,
                    risk="low",
                    reversible=False,
                    fingerprint=entry.fingerprint,
                    model_id=entry.model_id,
                )
            )
        total_bytes = sum(action.estimated_space_recovered for action in actions)
        session.plan = CleanupPlan.create(
            f"Remove {len(actions)} exact cleanup candidates ({total_bytes} bytes estimated)",
            tuple(actions),
        )
        self._emit(
            session,
            "plan_created",
            "Exact cleanup plan created",
            checkpoint="Build Plan",
            detail={
                "plan_id": session.plan.id,
                "manifest_digest": session.plan.manifest_digest,
                "actions": len(actions),
                "estimated_bytes": total_bytes,
            },
        )
        self._emit(session, "checkpoint_completed", "Cleanup plan ready", checkpoint="Build Plan")
        session.state = "AWAITING_APPROVAL"
        self._emit(
            session,
            "approval_requested",
            "Review the exact targets before approving execution",
            checkpoint="Approval",
            detail={"plan_id": session.plan.id, "manifest_digest": session.plan.manifest_digest},
        )
        return session

    def get(self, session_id: str) -> AgentSession:
        return self.store.load(session_id)

    def list(self) -> list[AgentSession]:
        return self.store.list()

    async def start_coding(
        self, workspace_root: str | Path, request: str, *, active_model_id: str
    ) -> CodingSession:
        if self.coding is None:
            raise RuntimeError("coding agent is not configured")
        workspace = Path(workspace_root).expanduser().resolve()
        if self.coding_workspace_roots is not None and not any(
            workspace == allowed or allowed in workspace.parents
            for allowed in self.coding_workspace_roots
        ):
            raise PermissionError("coding workspace is outside configured allowed roots")
        return await self.coding.start(workspace, request, active_model_id=active_model_id)

    def get_coding(self, session_id: str) -> CodingSession:
        if self.coding is None:
            raise RuntimeError("coding agent is not configured")
        return self.coding.get(session_id)

    def list_coding(self) -> list[CodingSession]:
        return self.coding.list() if self.coding is not None else []

    def reject_coding(
        self, session_id: str, *, plan_id: str, manifest_digest: str
    ) -> CodingSession:
        if self.coding is None:
            raise RuntimeError("coding agent is not configured")
        return self.coding.reject(session_id, plan_id=plan_id, manifest_digest=manifest_digest)

    async def approve_coding_and_execute(
        self, session_id: str, *, plan_id: str, manifest_digest: str
    ) -> CodingSession:
        if self.coding is None:
            raise RuntimeError("coding agent is not configured")
        return await self.coding.approve_and_execute(
            session_id, plan_id=plan_id, manifest_digest=manifest_digest
        )

    def reject(self, session_id: str, *, plan_id: str, manifest_digest: str) -> AgentSession:
        session = self.get(session_id)
        if session.state != "AWAITING_APPROVAL" or session.plan is None:
            raise RuntimeError("session is not waiting for approval")
        if session.plan.id != plan_id or session.plan.manifest_digest != manifest_digest:
            raise RuntimeError("rejection does not match current plan")
        session.state = "REJECTED"
        self._emit(session, "plan_rejected", "Cleanup plan rejected", checkpoint="Approval")
        return session

    async def approve_and_execute(
        self,
        session_id: str,
        *,
        plan_id: str,
        manifest_digest: str,
    ) -> AgentSession:
        session = self.get(session_id)
        if (
            session.state != "AWAITING_APPROVAL"
            or session.plan is None
            or session.baseline is None
        ):
            raise RuntimeError("session is not waiting for approval")
        ledger = ApprovalLedger()
        ledger.approve(session.plan, plan_id=plan_id, manifest_digest=manifest_digest)
        self._emit(
            session, "plan_approved", "Exact cleanup manifest approved", checkpoint="Approval"
        )
        self._emit(session, "checkpoint_completed", "Approval recorded", checkpoint="Approval")

        session.state = "EXECUTING"
        self._emit(
            session, "execution_started", "Executing approved actions", checkpoint="Execute"
        )
        cache = ModelCache(self.cache_root, active_model_ids=set(session.active_model_ids))
        executor = ExactActionExecutor(session.workspace_root, session.baseline, cache)
        execution_failed = False
        removed_models: list[str] = []
        for action in session.plan.actions:
            try:
                ledger.authorize(session.plan, action)
                recovered = executor.execute(action)
            except Exception as exc:  # noqa: BLE001 - exact action failure boundary
                execution_failed = True
                result = ActionResult(
                    action_id=action.action_id,
                    success=False,
                    message=str(exc),
                )
                session.action_results.append(result)
                self._emit(
                    session,
                    "tool_failed",
                    f"Action failed: {action.target}",
                    checkpoint="Execute",
                    detail=result.model_dump(mode="json"),
                )
                break
            result = ActionResult(
                action_id=action.action_id,
                success=True,
                bytes_recovered=recovered,
                message=f"Removed exact approved target: {action.target}",
            )
            session.action_results.append(result)
            if action.domain == "model_cache" and action.model_id:
                removed_models.append(action.model_id)
            self._emit(
                session,
                "action_completed",
                result.message,
                checkpoint="Execute",
                detail=result.model_dump(mode="json"),
            )
        if execution_failed:
            self._emit(
                session,
                "checkpoint_failed",
                "Execution stopped after a failed action",
                checkpoint="Execute",
            )
        else:
            self._emit(
                session, "checkpoint_completed", "Approved actions executed", checkpoint="Execute"
            )

        session.state = "VERIFYING"
        self._emit(
            session,
            "verification_started",
            "Running repository and model verification",
            checkpoint="Verify",
        )
        session.verification = await self.verifier.verify(
            Path(session.workspace_root),
            removed_model_ids=tuple(removed_models),
            active_model_ids=set(session.active_model_ids),
        )
        if session.verification.passed and not execution_failed:
            self._emit(
                session, "verification_completed", "Verification passed", checkpoint="Verify"
            )
            self._emit(
                session, "checkpoint_completed", "Verification complete", checkpoint="Verify"
            )
        else:
            self._emit(
                session, "verification_completed", "Verification failed", checkpoint="Verify"
            )
            self._emit(
                session, "checkpoint_failed", "Verification did not pass", checkpoint="Verify"
            )

        session.report = self._build_report(session)
        if session.verification.passed and not execution_failed:
            session.state = "COMPLETE"
            self._emit(session, "session_completed", "Cleanup complete", checkpoint="Complete")
            self._emit(
                session, "checkpoint_completed", "Completion report ready", checkpoint="Complete"
            )
        else:
            session.state = "FAILED"
            self._emit(
                session, "session_failed", "Cleanup failed; review action and verification details"
            )
        return session

    @staticmethod
    def _build_report(session: AgentSession) -> CompletionReport:
        action_by_id = {
            action.action_id: action for action in session.plan.actions if session.plan is not None
        }
        repository_files = 0
        repository_dirs = 0
        model_caches = 0
        repository_bytes = 0
        model_bytes = 0
        failed: list[str] = []
        for result in session.action_results:
            action = action_by_id[result.action_id]
            if not result.success:
                failed.append(result.message)
                continue
            if action.domain == "model_cache":
                model_caches += 1
                model_bytes += result.bytes_recovered
            elif action.action_type == "remove_directory":
                repository_dirs += 1
                repository_bytes += result.bytes_recovered
            else:
                repository_files += 1
                repository_bytes += result.bytes_recovered
        removed_ids = {
            action_by_id[result.action_id].model_id
            for result in session.action_results
            if result.success and action_by_id[result.action_id].domain == "model_cache"
        }
        retained = tuple(
            entry.model_id
            for entry in session.model_inventory
            if entry.model_id not in removed_ids
        )
        return CompletionReport(
            repository_files_removed=repository_files,
            repository_directories_removed=repository_dirs,
            model_caches_removed=model_caches,
            repository_bytes_recovered=repository_bytes,
            model_bytes_recovered=model_bytes,
            retained_models=retained,
            failed_actions=tuple(failed),
            final_git_status=session.verification.git_status if session.verification else "",
        )
