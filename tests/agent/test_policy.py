from pathlib import Path

import pytest

from joist_llm.agent.models import CleanupAction, CleanupPlan
from joist_llm.agent.policy import ApprovalLedger, AuthorizationError


def _action(target: Path, *, fingerprint: str = "v1") -> CleanupAction:
    return CleanupAction.create(
        domain="repository",
        action_type="remove_file",
        target=target,
        reason="generated test artifact",
        evidence=("untracked generated file",),
        estimated_space_recovered=4,
        risk="low",
        reversible=False,
        fingerprint=fingerprint,
    )


def test_unapproved_destructive_action_is_rejected(tmp_path):
    action = _action(tmp_path / "artifact.log")
    plan = CleanupPlan.create("remove generated artifact", (action,))

    with pytest.raises(AuthorizationError, match="not approved"):
        ApprovalLedger().authorize(plan, action)


def test_approved_manifest_authorizes_its_exact_action(tmp_path):
    action = _action(tmp_path / "artifact.log")
    plan = CleanupPlan.create("remove generated artifact", (action,))
    ledger = ApprovalLedger()
    ledger.approve(plan, plan_id=plan.id, manifest_digest=plan.manifest_digest)

    ledger.authorize(plan, action)


def test_scope_escape_is_rejected_during_approved_plan(tmp_path):
    approved = _action(tmp_path / "approved.log")
    discovered_later = _action(tmp_path / "not-approved.log")
    plan = CleanupPlan.create("remove one generated artifact", (approved,))
    ledger = ApprovalLedger()
    ledger.approve(plan, plan_id=plan.id, manifest_digest=plan.manifest_digest)

    with pytest.raises(AuthorizationError, match="outside the approved"):
        ledger.authorize(plan, discovered_later)


def test_approval_cannot_authorize_a_mutated_plan(tmp_path):
    action = _action(tmp_path / "artifact.log")
    plan = CleanupPlan.create("original plan", (action,))
    ledger = ApprovalLedger()
    ledger.approve(plan, plan_id=plan.id, manifest_digest=plan.manifest_digest)
    mutated = plan.model_copy(update={"summary": "silently expanded plan"})

    with pytest.raises(AuthorizationError, match="manifest has changed"):
        ledger.authorize(mutated, action)
