from __future__ import annotations

import difflib
from collections.abc import Callable
from pathlib import Path

from joist_llm.agent.coding_commands import AuthorizedCommandExecutor
from joist_llm.agent.coding_model import CodingProposal, ProposedEdit
from joist_llm.agent.coding_models import (
    CodingAction,
    CodingPlan,
    EditOperation,
    ValidationCommand,
    canonical_digest,
)
from joist_llm.agent.coding_workspace import CodingWorkspaceContext, CodingWorkspaceIntelligence
from joist_llm.agent.workspace import fingerprint_path


class CodingPlanBuilder:
    """Canonicalizes model proposals into bounded, previewable coding manifests."""

    def __init__(
        self,
        command_executor_factory: Callable[[Path], AuthorizedCommandExecutor],
    ) -> None:
        self.command_executor_factory = command_executor_factory

    def materialize_plan(
        self,
        root: Path,
        context: CodingWorkspaceContext,
        proposal: CodingProposal,
    ) -> tuple[CodingPlan, tuple[EditOperation, ...]]:
        actions: list[CodingAction] = []
        for item in proposal.actions:
            if item.action_type == "rename_file":
                raise ValueError("rename_file is not supported in the Phase 2 edit primitive")
            relative = Path(item.target)
            if not CodingWorkspaceIntelligence._safe_relative(relative):
                raise ValueError(f"unsafe or secret-like coding target: {item.target}")
            target = (root / relative).resolve()
            if not target.is_relative_to(root) or not CodingWorkspaceIntelligence._safe_relative(
                target.relative_to(root)
            ):
                raise ValueError(
                    f"resolved coding target is outside safe workspace scope: {item.target}"
                )
            canonical_relative = target.relative_to(root)
            if any(
                canonical_relative == Path(ignored.rstrip("/"))
                or canonical_relative.is_relative_to(Path(ignored.rstrip("/")))
                for ignored in context.ignored_paths
            ):
                raise ValueError(
                    f"coding target is Git-ignored and cannot be diff-verified: {item.target}"
                )
            fingerprint = fingerprint_path(target)
            if item.action_type == "create_file" and fingerprint != "absent":
                raise ValueError(f"create target already exists: {item.target}")
            if item.action_type != "create_file" and fingerprint == "absent":
                raise ValueError(f"planned target is absent: {item.target}")
            dirty = str(relative) in (
                set(context.snapshot.tracked_modifications) | set(context.snapshot.untracked_files)
            )
            if dirty and not item.allow_preexisting_user_change:
                raise ValueError(f"pre-existing user change was not disclosed: {item.target}")
            actions.append(
                CodingAction.create(
                    workspace_root=root,
                    action_type=item.action_type,
                    target=target,
                    reason=item.reason,
                    evidence=item.evidence,
                    expected_change=item.expected_change,
                    risk=item.risk,
                    fingerprint=fingerprint,
                    allow_preexisting_user_change=item.allow_preexisting_user_change,
                )
            )
        validations = tuple(ValidationCommand(**item.model_dump()) for item in proposal.validation)
        if not validations:
            raise ValueError("coding plan must include at least one validation command")
        plan = CodingPlan.create(
            summary=proposal.summary,
            workspace_root=root,
            base_repository_state=context.base_repository_state,
            intended_behavior=proposal.intended_behavior,
            actions=tuple(actions),
            validation=validations,
        )
        executor = self.command_executor_factory(root)
        for validation in validations:
            executor.validate(validation.command)
        operations = self.materialize_edits(root, plan, proposal.edits)
        planned_action_ids = {action.action_id for action in plan.actions}
        edited_action_ids = {operation.action_id for operation in operations}
        if edited_action_ids != planned_action_ids:
            raise ValueError("every planned file action must have an initial structured edit")
        plan = plan.bind_initial_edits(
            edit_digest=canonical_digest(
                [operation.model_dump(mode="json") for operation in operations]
            ),
            proposed_diff=self._preview_initial_edits(root, plan, operations),
        )
        return plan, operations

    def _preview_initial_edits(
        self,
        root: Path,
        plan: CodingPlan,
        operations: tuple[EditOperation, ...],
    ) -> str:
        action_by_id = {action.action_id: action for action in plan.actions}
        values: dict[str, str | None] = {
            action.action_id: (
                Path(action.target).read_text()
                if Path(action.target).is_file() and not Path(action.target).is_symlink()
                else None
            )
            for action in plan.actions
        }
        before = dict(values)
        for operation in operations:
            current = values[operation.action_id]
            if operation.kind == "replace_text":
                if current is None or operation.old_text is None or operation.new_text is None:
                    raise ValueError("invalid replace_text preview")
                if current.count(operation.old_text) != 1:
                    raise ValueError("replace_text preview did not match exactly once")
                values[operation.action_id] = current.replace(
                    operation.old_text, operation.new_text, 1
                )
            elif operation.kind in {"write_file", "create_file"}:
                values[operation.action_id] = operation.content
            elif operation.kind == "delete_file":
                values[operation.action_id] = None
        parts: list[str] = []
        for action_id, initial in before.items():
            final = values[action_id]
            if initial == final:
                continue
            relative = self._relative(root, action_by_id[action_id].target)
            parts.append(
                "".join(
                    difflib.unified_diff(
                        [] if initial is None else initial.splitlines(keepends=True),
                        [] if final is None else final.splitlines(keepends=True),
                        fromfile=f"a/{relative}",
                        tofile=f"b/{relative}",
                    )
                )
            )
        return "\n".join(part for part in parts if part)

    def materialize_edits(
        self, root: Path, plan: CodingPlan, edits: tuple[ProposedEdit, ...]
    ) -> tuple[EditOperation, ...]:
        action_by_target = {Path(action.target): action for action in plan.actions}
        operations: list[EditOperation] = []
        for item in edits:
            relative = Path(item.target)
            if not CodingWorkspaceIntelligence._safe_relative(relative):
                raise ValueError(f"unsafe correction target: {item.target}")
            target = (root / relative).resolve()
            if not target.is_relative_to(root) or not CodingWorkspaceIntelligence._safe_relative(
                target.relative_to(root)
            ):
                raise ValueError(
                    f"resolved edit target is outside safe workspace scope: {item.target}"
                )
            action = action_by_target.get(target)
            if action is None:
                raise ValueError(f"edit target is outside approved coding scope: {item.target}")
            operations.append(
                EditOperation(
                    action_id=action.action_id,
                    target=str(target),
                    kind=item.kind,
                    old_text=item.old_text,
                    new_text=item.new_text,
                    content=item.content,
                )
            )
        if not operations:
            raise ValueError("coding proposal did not contain an implementation edit")
        return tuple(operations)

    @staticmethod
    def _relative(root: Path, target: str) -> str:
        return str(Path(target).relative_to(root))
