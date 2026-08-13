from pathlib import Path

import pytest

from joist_llm.agent.coding_edits import AuthorizedEditor, EditAuthorizationError
from joist_llm.agent.coding_models import CodingAction, CodingPlan, EditOperation
from joist_llm.agent.policy import ApprovalLedger
from joist_llm.agent.workspace import WorkspaceSnapshot, fingerprint_path


def _snapshot(root: Path, *, dirty: tuple[str, ...] = ()) -> WorkspaceSnapshot:
    return WorkspaceSnapshot(
        root=str(root.resolve()),
        branch="main",
        head="abc",
        status_porcelain="",
        tracked_modifications=dirty,
        untracked_files=(),
    )


def _plan(root: Path, target: Path, *, fingerprint: str, allow_dirty: bool = False):
    action = CodingAction.create(
        workspace_root=root,
        action_type="modify_file",
        target=target,
        reason="bounded change",
        expected_change="update value",
        fingerprint=fingerprint,
        allow_preexisting_user_change=allow_dirty,
    )
    plan = CodingPlan.create(
        summary="change value",
        workspace_root=root,
        base_repository_state="base",
        intended_behavior=("value changes",),
        actions=(action,),
        validation=(),
    )
    return plan, action


def test_edit_cannot_occur_before_plan_approval(tmp_path: Path):
    target = tmp_path / "app.py"
    target.write_text("VALUE = 1\n")
    plan, action = _plan(tmp_path, target, fingerprint=fingerprint_path(target))
    operation = EditOperation(
        action_id=action.action_id,
        target=str(target),
        kind="replace_text",
        old_text="VALUE = 1",
        new_text="VALUE = 2",
    )
    editor = AuthorizedEditor(tmp_path, _snapshot(tmp_path))
    with pytest.raises(EditAuthorizationError, match="not approved"):
        editor.apply(plan, ApprovalLedger(), operation, expected_fingerprint=action.fingerprint)
    assert target.read_text() == "VALUE = 1\n"


def test_authorized_edit_records_fingerprints_and_allows_same_target_correction(tmp_path: Path):
    target = tmp_path / "app.py"
    target.write_text("VALUE = 1\n")
    plan, action = _plan(tmp_path, target, fingerprint=fingerprint_path(target))
    ledger = ApprovalLedger()
    ledger.approve(plan, plan_id=plan.id, manifest_digest=plan.manifest_digest)
    editor = AuthorizedEditor(tmp_path, _snapshot(tmp_path))
    first = editor.apply(
        plan,
        ledger,
        EditOperation(
            action_id=action.action_id,
            target=str(target),
            kind="replace_text",
            old_text="VALUE = 1",
            new_text="VALUE = 2",
        ),
        expected_fingerprint=action.fingerprint,
    )
    second = editor.apply(
        plan,
        ledger,
        EditOperation(
            action_id=action.action_id,
            target=str(target),
            kind="replace_text",
            old_text="VALUE = 2",
            new_text="VALUE = 3",
        ),
        expected_fingerprint=first.after_fingerprint,
    )
    assert first.success and second.success
    assert second.before_fingerprint == first.after_fingerprint
    assert target.read_text() == "VALUE = 3\n"


def test_authorized_edit_rejects_scope_escape_and_target_drift(tmp_path: Path):
    target = tmp_path / "app.py"
    target.write_text("before\n")
    plan, action = _plan(tmp_path, target, fingerprint=fingerprint_path(target))
    ledger = ApprovalLedger()
    ledger.approve(plan, plan_id=plan.id, manifest_digest=plan.manifest_digest)
    editor = AuthorizedEditor(tmp_path, _snapshot(tmp_path))
    outside = tmp_path.parent / "outside.py"
    outside.write_text("outside\n")
    with pytest.raises(EditAuthorizationError, match="workspace root|approved exact target"):
        editor.apply(
            plan,
            ledger,
            EditOperation(
                action_id=action.action_id,
                target=str(outside),
                kind="write_file",
                content="owned\n",
            ),
            expected_fingerprint=action.fingerprint,
        )
    target.write_text("human changed after approval\n")
    with pytest.raises(EditAuthorizationError, match="changed after planning"):
        editor.apply(
            plan,
            ledger,
            EditOperation(
                action_id=action.action_id,
                target=str(target),
                kind="write_file",
                content="agent\n",
            ),
            expected_fingerprint=action.fingerprint,
        )
    assert target.read_text() == "human changed after approval\n"


def test_preexisting_dirty_file_requires_explicit_disclosure(tmp_path: Path):
    target = tmp_path / "app.py"
    target.write_text("user work\n")
    plan, action = _plan(tmp_path, target, fingerprint=fingerprint_path(target), allow_dirty=False)
    ledger = ApprovalLedger()
    ledger.approve(plan, plan_id=plan.id, manifest_digest=plan.manifest_digest)
    with pytest.raises(EditAuthorizationError, match="pre-existing user change"):
        AuthorizedEditor(tmp_path, _snapshot(tmp_path, dirty=("app.py",))).apply(
            plan,
            ledger,
            EditOperation(
                action_id=action.action_id,
                target=str(target),
                kind="write_file",
                content="agent\n",
            ),
            expected_fingerprint=action.fingerprint,
        )
    assert target.read_text() == "user work\n"


def test_authorized_create_file_requires_absent_exact_target(tmp_path: Path):
    target = tmp_path / "new.py"
    action = CodingAction.create(
        workspace_root=tmp_path,
        action_type="create_file",
        target=target,
        reason="add focused test helper",
        expected_change="create helper",
        fingerprint="absent",
    )
    plan = CodingPlan.create(
        summary="create helper",
        workspace_root=tmp_path,
        base_repository_state="base",
        intended_behavior=("helper exists",),
        actions=(action,),
        validation=(),
    )
    ledger = ApprovalLedger()
    ledger.approve(plan, plan_id=plan.id, manifest_digest=plan.manifest_digest)
    result = AuthorizedEditor(tmp_path, _snapshot(tmp_path)).apply(
        plan,
        ledger,
        EditOperation(
            action_id=action.action_id,
            target=str(target),
            kind="create_file",
            content="VALUE = 1\n",
        ),
        expected_fingerprint="absent",
    )
    assert result.before_fingerprint == "absent"
    assert result.after_fingerprint != "absent"
    assert target.read_text() == "VALUE = 1\n"
