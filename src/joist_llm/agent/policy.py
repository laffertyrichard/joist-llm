from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


class AuthorizableAction(Protocol):
    action_id: str

    def authorization_signature(self) -> str: ...


class AuthorizablePlan(Protocol):
    id: str
    manifest_digest: str
    actions: tuple[AuthorizableAction, ...]

    def calculate_manifest_digest(self) -> str: ...


class AuthorizationError(RuntimeError):
    """An action did not satisfy the approved exact manifest."""


@dataclass(frozen=True)
class ApprovalRecord:
    plan_id: str
    manifest_digest: str
    action_signatures: dict[str, str]


class ApprovalLedger:
    """Binds one human approval to one immutable action manifest."""

    def __init__(self) -> None:
        self._approvals: dict[str, ApprovalRecord] = {}
        self._rejected: set[str] = set()

    def approve(self, plan: AuthorizablePlan, *, plan_id: str, manifest_digest: str) -> None:
        if plan.id != plan_id or plan.manifest_digest != manifest_digest:
            raise AuthorizationError("approval does not match the displayed plan")
        if plan.calculate_manifest_digest() != plan.manifest_digest:
            raise AuthorizationError("plan was mutated before approval")
        if plan.id in self._rejected:
            raise AuthorizationError("rejected plan cannot be approved")
        self._approvals[plan.id] = ApprovalRecord(
            plan_id=plan.id,
            manifest_digest=plan.manifest_digest,
            action_signatures={
                action.action_id: action.authorization_signature() for action in plan.actions
            },
        )

    def reject(self, plan: AuthorizablePlan) -> None:
        self._approvals.pop(plan.id, None)
        self._rejected.add(plan.id)

    def authorize_plan(self, plan: AuthorizablePlan) -> None:
        record = self._approvals.get(plan.id)
        if record is None:
            raise AuthorizationError(f"plan {plan.id} is not approved")
        if plan.calculate_manifest_digest() != record.manifest_digest:
            raise AuthorizationError("approved plan manifest has changed")

    def authorize(self, plan: AuthorizablePlan, action: AuthorizableAction) -> None:
        self.authorize_plan(plan)
        record = self._approvals[plan.id]
        expected = record.action_signatures.get(action.action_id)
        if expected is None or expected != action.authorization_signature():
            raise AuthorizationError(
                f"action {action.action_id} is outside the approved plan manifest"
            )
