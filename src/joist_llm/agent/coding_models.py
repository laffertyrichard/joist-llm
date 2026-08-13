from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, model_validator

CodingActionType = Literal["modify_file", "create_file", "delete_file", "rename_file"]
EditKind = Literal["replace_text", "write_file", "create_file", "delete_file"]
CodingState = Literal[
    "IDLE",
    "INSPECTING",
    "PLANNING",
    "AWAITING_APPROVAL",
    "EDITING",
    "RUNNING",
    "TESTING",
    "DIFF_REVIEW",
    "VERIFYING",
    "COMPLETE",
    "FAILED",
    "CANCELLED",
    "REJECTED",
]
Risk = Literal["low", "medium", "high"]


def canonical_digest(value: object) -> str:
    body = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(body.encode()).hexdigest()


class CodingAction(BaseModel):
    model_config = ConfigDict(frozen=True)

    action_id: str
    action_type: CodingActionType
    target: str
    reason: str
    evidence: tuple[str, ...] = ()
    expected_change: str
    risk: Risk = "low"
    authorization_scope: Literal["exact_file"] = "exact_file"
    fingerprint: str
    allow_preexisting_user_change: bool = False

    @classmethod
    def create(
        cls,
        *,
        workspace_root: str | Path,
        action_type: CodingActionType,
        target: str | Path,
        reason: str,
        expected_change: str,
        fingerprint: str,
        evidence: tuple[str, ...] = (),
        risk: Risk = "low",
        allow_preexisting_user_change: bool = False,
    ) -> CodingAction:
        root = Path(workspace_root).expanduser().resolve()
        raw = Path(target).expanduser()
        canonical = (root / raw).resolve() if not raw.is_absolute() else raw.resolve()
        if canonical == root or not canonical.is_relative_to(root):
            raise ValueError("coding target escaped canonical workspace")
        identity = {
            "action_type": action_type,
            "target": str(canonical),
            "fingerprint": fingerprint,
        }
        return cls(
            action_id=f"action-{canonical_digest(identity)[:16]}",
            action_type=action_type,
            target=str(canonical),
            reason=reason,
            evidence=evidence,
            expected_change=expected_change,
            risk=risk,
            fingerprint=fingerprint,
            allow_preexisting_user_change=allow_preexisting_user_change,
        )

    def authorization_signature(self) -> str:
        return canonical_digest(self.model_dump(mode="json"))


class ValidationCommand(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: str
    command: tuple[str, ...]
    purpose: str
    timeout_seconds: float = Field(default=300, gt=0, le=900)

    @model_validator(mode="after")
    def command_is_argv(self) -> ValidationCommand:
        if not self.command or any(not part or "\x00" in part for part in self.command):
            raise ValueError("validation command must be non-empty argv")
        return self


class CodingPlan(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str
    created_at: datetime
    summary: str
    workspace_root: str
    base_repository_state: str
    intended_behavior: tuple[str, ...]
    actions: tuple[CodingAction, ...]
    validation: tuple[ValidationCommand, ...]
    initial_edit_digest: str = "unbound"
    proposed_diff: str = ""
    manifest_digest: str

    @classmethod
    def create(
        cls,
        *,
        summary: str,
        workspace_root: str | Path,
        base_repository_state: str,
        intended_behavior: tuple[str, ...],
        actions: tuple[CodingAction, ...],
        validation: tuple[ValidationCommand, ...],
        initial_edit_digest: str = "unbound",
        proposed_diff: str = "",
    ) -> CodingPlan:
        root = Path(workspace_root).expanduser().resolve()
        if len({action.action_id for action in actions}) != len(actions):
            raise ValueError("coding plan contains duplicate action IDs")
        for action in actions:
            target = Path(action.target)
            if target == root or not target.is_relative_to(root):
                raise ValueError("coding plan target escaped canonical workspace")
        plan_id = f"coding-plan-{uuid4().hex}"
        created_at = datetime.now(UTC)
        payload = cls._manifest_payload(
            plan_id,
            created_at,
            summary,
            str(root),
            base_repository_state,
            intended_behavior,
            actions,
            validation,
            initial_edit_digest,
            proposed_diff,
        )
        return cls(
            id=plan_id,
            created_at=created_at,
            summary=summary,
            workspace_root=str(root),
            base_repository_state=base_repository_state,
            intended_behavior=intended_behavior,
            actions=actions,
            validation=validation,
            initial_edit_digest=initial_edit_digest,
            proposed_diff=proposed_diff,
            manifest_digest=canonical_digest(payload),
        )

    @staticmethod
    def _manifest_payload(
        plan_id: str,
        created_at: datetime,
        summary: str,
        workspace_root: str,
        base_repository_state: str,
        intended_behavior: tuple[str, ...],
        actions: tuple[CodingAction, ...],
        validation: tuple[ValidationCommand, ...],
        initial_edit_digest: str,
        proposed_diff: str,
    ) -> dict:
        return {
            "id": plan_id,
            "created_at": created_at.isoformat(),
            "summary": summary,
            "workspace_root": workspace_root,
            "base_repository_state": base_repository_state,
            "intended_behavior": list(intended_behavior),
            "actions": [action.model_dump(mode="json") for action in actions],
            "validation": [command.model_dump(mode="json") for command in validation],
            "initial_edit_digest": initial_edit_digest,
            "proposed_diff": proposed_diff,
        }

    def calculate_manifest_digest(self) -> str:
        return canonical_digest(
            self._manifest_payload(
                self.id,
                self.created_at,
                self.summary,
                self.workspace_root,
                self.base_repository_state,
                self.intended_behavior,
                self.actions,
                self.validation,
                self.initial_edit_digest,
                self.proposed_diff,
            )
        )

    def bind_initial_edits(self, *, edit_digest: str, proposed_diff: str) -> CodingPlan:
        rebound = self.model_copy(
            update={
                "initial_edit_digest": edit_digest,
                "proposed_diff": proposed_diff,
            }
        )
        return rebound.model_copy(update={"manifest_digest": rebound.calculate_manifest_digest()})


class EditOperation(BaseModel):
    model_config = ConfigDict(frozen=True)

    operation_id: str = Field(default_factory=lambda: f"edit-{uuid4().hex}")
    action_id: str
    target: str
    kind: EditKind
    old_text: str | None = None
    new_text: str | None = None
    content: str | None = None

    @model_validator(mode="after")
    def shape_matches_kind(self) -> EditOperation:
        if self.kind == "replace_text" and (self.old_text is None or self.new_text is None):
            raise ValueError("replace_text requires old_text and new_text")
        if self.kind in {"write_file", "create_file"} and self.content is None:
            raise ValueError(f"{self.kind} requires content")
        return self


class EditResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    operation_id: str
    action_id: str
    target: str
    success: bool
    before_fingerprint: str
    after_fingerprint: str
    diff: str = ""
    message: str


class CodingCommandResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: str
    command: tuple[str, ...]
    purpose: str
    exit_code: int | None
    passed: bool
    stdout: str = ""
    stderr: str = ""
    timed_out: bool = False
    phase: Literal["focused", "final"]
    correction_cycle: int = 0


class DiffReview(BaseModel):
    model_config = ConfigDict(frozen=True)

    changed_files: tuple[str, ...]
    created_files: tuple[str, ...]
    deleted_files: tuple[str, ...]
    unexpected_files: tuple[str, ...]
    unified_diff: str
    passed: bool


class ImplementationReview(BaseModel):
    model_config = ConfigDict(frozen=True)

    requested_behavior: tuple[str, ...]
    scope_checks: tuple[str, ...]
    quality_checks: tuple[str, ...]
    concerns: tuple[str, ...] = ()
    passed: bool = True


class CodingVerification(BaseModel):
    model_config = ConfigDict(frozen=True)

    checks: tuple[CodingCommandResult, ...]
    diff_scope_passed: bool
    passed: bool


class CodingReport(BaseModel):
    model_config = ConfigDict(frozen=True)

    task: str
    modified_files: tuple[str, ...]
    created_files: tuple[str, ...]
    deleted_files: tuple[str, ...]
    validation_summary: tuple[str, ...]
    preexisting_changes: tuple[str, ...]
    final_git_status: str
    concerns: tuple[str, ...] = ()
