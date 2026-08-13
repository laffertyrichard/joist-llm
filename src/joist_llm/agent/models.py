from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

Domain = Literal["repository", "model_cache"]
ActionType = Literal[
    "remove_file", "remove_directory", "remove_model_cache", "modify_file", "remove_dependency"
]
Risk = Literal["low", "medium", "high"]


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _digest(value: object) -> str:
    body = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(body.encode()).hexdigest()


class CleanupAction(BaseModel):
    model_config = ConfigDict(frozen=True)

    action_id: str
    domain: Domain
    action_type: ActionType
    target: str
    reason: str
    evidence: tuple[str, ...] = ()
    estimated_space_recovered: int = Field(default=0, ge=0)
    risk: Risk
    reversible: bool
    fingerprint: str
    model_id: str | None = None

    @classmethod
    def create(
        cls,
        *,
        domain: Domain,
        action_type: ActionType,
        target: str | Path,
        reason: str,
        evidence: tuple[str, ...] = (),
        estimated_space_recovered: int = 0,
        risk: Risk,
        reversible: bool,
        fingerprint: str,
        model_id: str | None = None,
    ) -> CleanupAction:
        canonical_target = str(Path(target).expanduser().absolute())
        identity = {
            "domain": domain,
            "action_type": action_type,
            "target": canonical_target,
            "fingerprint": fingerprint,
            "model_id": model_id,
        }
        return cls(
            action_id=f"action-{_digest(identity)[:16]}",
            domain=domain,
            action_type=action_type,
            target=canonical_target,
            reason=reason,
            evidence=evidence,
            estimated_space_recovered=estimated_space_recovered,
            risk=risk,
            reversible=reversible,
            fingerprint=fingerprint,
            model_id=model_id,
        )

    def authorization_signature(self) -> str:
        return _digest(self.model_dump(mode="json"))


class CleanupPlan(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str
    created_at: datetime
    summary: str
    actions: tuple[CleanupAction, ...]
    manifest_digest: str

    @classmethod
    def create(cls, summary: str, actions: tuple[CleanupAction, ...]) -> CleanupPlan:
        if len({a.action_id for a in actions}) != len(actions):
            raise ValueError("cleanup plan contains duplicate action IDs")
        plan_id = f"plan-{uuid4().hex}"
        created_at = utc_now()
        payload = cls._manifest_payload(plan_id, created_at, summary, actions)
        return cls(
            id=plan_id,
            created_at=created_at,
            summary=summary,
            actions=actions,
            manifest_digest=_digest(payload),
        )

    @staticmethod
    def _manifest_payload(
        plan_id: str,
        created_at: datetime,
        summary: str,
        actions: tuple[CleanupAction, ...],
    ) -> dict:
        return {
            "id": plan_id,
            "created_at": created_at.isoformat(),
            "summary": summary,
            "actions": [a.model_dump(mode="json") for a in actions],
        }

    def calculate_manifest_digest(self) -> str:
        return _digest(
            self._manifest_payload(self.id, self.created_at, self.summary, self.actions)
        )


WorkflowState = Literal[
    "IDLE",
    "INSPECTING",
    "ANALYZING",
    "PLANNING",
    "AWAITING_APPROVAL",
    "EXECUTING",
    "VERIFYING",
    "COMPLETE",
    "FAILED",
    "CANCELLED",
    "REJECTED",
]


class AgentEvent(BaseModel):
    model_config = ConfigDict(frozen=True)

    sequence: int
    type: str
    created_at: datetime = Field(default_factory=utc_now)
    checkpoint: str | None = None
    summary: str
    detail: dict[str, Any] = Field(default_factory=dict)


class ActionResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    action_id: str
    success: bool
    bytes_recovered: int = 0
    message: str


class CommandCheck(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: str
    command: tuple[str, ...]
    exit_code: int | None
    passed: bool
    output: str = ""
    timed_out: bool = False


class VerificationResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    checks: tuple[CommandCheck, ...]
    model_rescan_passed: bool
    git_status: str
    passed: bool


class CompletionReport(BaseModel):
    model_config = ConfigDict(frozen=True)

    repository_files_removed: int = 0
    repository_directories_removed: int = 0
    model_caches_removed: int = 0
    repository_bytes_recovered: int = 0
    model_bytes_recovered: int = 0
    retained_models: tuple[str, ...] = ()
    failed_actions: tuple[str, ...] = ()
    final_git_status: str = ""
