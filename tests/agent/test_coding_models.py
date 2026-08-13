from pathlib import Path

import pytest

from joist_llm.agent.coding_models import CodingAction, CodingPlan, ValidationCommand
from joist_llm.agent.policy import ApprovalLedger, AuthorizationError
from joist_llm.agent.workspace import fingerprint_path


def test_coding_plan_digest_binds_workspace_actions_and_validation(tmp_path: Path):
    target = tmp_path / "app.py"
    target.write_text("before\n")
    action = CodingAction.create(
        workspace_root=tmp_path,
        action_type="modify_file",
        target=target,
        reason="implement status",
        evidence=("existing endpoint pattern",),
        expected_change="return workspace status",
        fingerprint=fingerprint_path(target),
    )
    validation = ValidationCommand(
        name="focused tests",
        command=("pytest", "-q", "tests/test_status.py"),
        purpose="verify status",
    )
    plan = CodingPlan.create(
        summary="Add status",
        workspace_root=tmp_path,
        base_repository_state="base-v1",
        intended_behavior=("reports active workspace",),
        actions=(action,),
        validation=(validation,),
    )
    ledger = ApprovalLedger()
    ledger.approve(plan, plan_id=plan.id, manifest_digest=plan.manifest_digest)
    ledger.authorize(plan, action)

    mutated = plan.model_copy(update={"intended_behavior": ("also mutate auth",)})
    with pytest.raises(AuthorizationError, match="manifest has changed"):
        ledger.authorize(mutated, action)


def test_coding_action_rejects_workspace_escape(tmp_path: Path):
    with pytest.raises(ValueError, match="workspace"):
        CodingAction.create(
            workspace_root=tmp_path,
            action_type="create_file",
            target=tmp_path.parent / "outside.py",
            reason="unsafe",
            expected_change="escape",
            fingerprint="absent",
        )


def test_file_scope_does_not_authorize_new_target(tmp_path: Path):
    a = tmp_path / "a.py"
    c = tmp_path / "c.py"
    a.write_text("a")
    c.write_text("c")
    approved = CodingAction.create(
        workspace_root=tmp_path,
        action_type="modify_file",
        target=a,
        reason="approved",
        expected_change="change a",
        fingerprint=fingerprint_path(a),
    )
    unapproved = CodingAction.create(
        workspace_root=tmp_path,
        action_type="modify_file",
        target=c,
        reason="not approved",
        expected_change="change c",
        fingerprint=fingerprint_path(c),
    )
    plan = CodingPlan.create(
        summary="bounded",
        workspace_root=tmp_path,
        base_repository_state="base",
        intended_behavior=("bounded",),
        actions=(approved,),
        validation=(),
    )
    ledger = ApprovalLedger()
    ledger.approve(plan, plan_id=plan.id, manifest_digest=plan.manifest_digest)
    with pytest.raises(AuthorizationError, match="outside the approved"):
        ledger.authorize(plan, unapproved)
