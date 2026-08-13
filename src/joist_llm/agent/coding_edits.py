from __future__ import annotations

import difflib
import os
import tempfile
from pathlib import Path

from joist_llm.agent.coding_models import CodingAction, CodingPlan, EditOperation, EditResult
from joist_llm.agent.policy import ApprovalLedger, AuthorizationError
from joist_llm.agent.workspace import WorkspaceSnapshot, fingerprint_path


class EditAuthorizationError(RuntimeError):
    """A structured edit failed deterministic authorization or drift checks."""


class AuthorizedEditor:
    """Applies one structured operation to one exact file in an approved coding plan."""

    def __init__(self, workspace_root: str | Path, baseline: WorkspaceSnapshot) -> None:
        self.workspace_root = Path(workspace_root).expanduser().resolve()
        self.baseline = baseline
        if Path(baseline.root).resolve() != self.workspace_root:
            raise ValueError("baseline does not belong to canonical workspace")

    def apply(
        self,
        plan: CodingPlan,
        ledger: ApprovalLedger,
        operation: EditOperation,
        *,
        expected_fingerprint: str,
    ) -> EditResult:
        action = self._action_for(plan, operation)
        try:
            ledger.authorize(plan, action)
        except AuthorizationError as exc:
            raise EditAuthorizationError(str(exc)) from exc
        target = self._exact_target(action, operation)
        self._protect_user_work(action, target)
        current = fingerprint_path(target)
        if current != expected_fingerprint:
            raise EditAuthorizationError(
                f"target changed after planning or the last authorized edit: {target}"
            )
        before = target.read_text() if target.is_file() and not target.is_symlink() else None
        self._apply_operation(action, operation, target, before)
        after = target.read_text() if target.is_file() and not target.is_symlink() else None
        after_fingerprint = fingerprint_path(target)
        return EditResult(
            operation_id=operation.operation_id,
            action_id=action.action_id,
            target=str(target),
            success=True,
            before_fingerprint=current,
            after_fingerprint=after_fingerprint,
            diff=self._diff(target, before, after),
            message=f"Applied {operation.kind} to approved target {target}",
        )

    def _action_for(self, plan: CodingPlan, operation: EditOperation) -> CodingAction:
        action = next(
            (item for item in plan.actions if item.action_id == operation.action_id), None
        )
        if action is None:
            raise EditAuthorizationError(
                f"action {operation.action_id} is outside the approved plan manifest"
            )
        return action

    def _exact_target(self, action: CodingAction, operation: EditOperation) -> Path:
        raw = Path(operation.target).expanduser()
        target = (self.workspace_root / raw).resolve() if not raw.is_absolute() else raw.resolve()
        if target == self.workspace_root or not target.is_relative_to(self.workspace_root):
            raise EditAuthorizationError("edit target escaped workspace root")
        if str(target) != action.target:
            raise EditAuthorizationError("edit did not match the approved exact target")
        unresolved = self.workspace_root
        for part in target.relative_to(self.workspace_root).parts:
            unresolved = unresolved / part
            if unresolved.is_symlink():
                raise EditAuthorizationError("refusing to edit through a symlink")
        return target

    def _protect_user_work(self, action: CodingAction, target: Path) -> None:
        relative = str(target.relative_to(self.workspace_root))
        dirty = set(self.baseline.tracked_modifications) | set(self.baseline.untracked_files)
        if relative in dirty and not action.allow_preexisting_user_change:
            raise EditAuthorizationError(
                f"refusing to overwrite pre-existing user change without disclosure: {relative}"
            )

    def _apply_operation(
        self,
        action: CodingAction,
        operation: EditOperation,
        target: Path,
        before: str | None,
    ) -> None:
        if operation.kind == "replace_text":
            if action.action_type != "modify_file" or before is None:
                raise EditAuthorizationError("replace_text requires an approved existing file")
            assert operation.old_text is not None and operation.new_text is not None
            occurrences = before.count(operation.old_text)
            if occurrences != 1:
                raise EditAuthorizationError(
                    f"replace_text expected one exact occurrence, found {occurrences}"
                )
            self._atomic_write(target, before.replace(operation.old_text, operation.new_text, 1))
            return
        if operation.kind == "write_file":
            if action.action_type != "modify_file" or before is None:
                raise EditAuthorizationError("write_file requires an approved existing file")
            assert operation.content is not None
            self._atomic_write(target, operation.content)
            return
        if operation.kind == "create_file":
            if action.action_type != "create_file" or target.exists() or target.is_symlink():
                raise EditAuthorizationError("create_file requires an absent approved target")
            if not target.parent.exists() or not target.parent.is_dir():
                raise EditAuthorizationError("create_file parent directory must already exist")
            assert operation.content is not None
            self._atomic_write(target, operation.content)
            return
        if operation.kind == "delete_file":
            if action.action_type != "delete_file" or before is None:
                raise EditAuthorizationError("delete_file requires an approved existing file")
            target.unlink()
            return
        raise EditAuthorizationError(f"unsupported edit operation: {operation.kind}")

    @staticmethod
    def _atomic_write(target: Path, content: str) -> None:
        mode = target.stat().st_mode if target.exists() else None
        descriptor, temporary_name = tempfile.mkstemp(
            dir=target.parent,
            prefix=f".{target.name}.joist-",
            text=True,
        )
        temporary = Path(temporary_name)
        try:
            with os.fdopen(descriptor, "w") as handle:
                handle.write(content)
                handle.flush()
                os.fsync(handle.fileno())
            if mode is not None:
                os.chmod(temporary, mode)
            os.replace(temporary, target)
        finally:
            if temporary.exists():
                temporary.unlink()

    def _diff(self, target: Path, before: str | None, after: str | None) -> str:
        relative = str(target.relative_to(self.workspace_root))
        before_lines = [] if before is None else before.splitlines(keepends=True)
        after_lines = [] if after is None else after.splitlines(keepends=True)
        return "".join(
            difflib.unified_diff(
                before_lines,
                after_lines,
                fromfile=f"a/{relative}",
                tofile=f"b/{relative}",
            )
        )
