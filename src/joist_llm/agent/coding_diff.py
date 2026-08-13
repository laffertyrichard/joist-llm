from __future__ import annotations

import difflib
from pathlib import Path
from typing import TYPE_CHECKING

from joist_llm.agent.coding_models import DiffReview
from joist_llm.agent.coding_workspace import CodingWorkspaceIntelligence
from joist_llm.agent.workspace import WorkspaceInspector, fingerprint_path

if TYPE_CHECKING:
    from joist_llm.agent.coding_runtime import CodingSession


class CodingRepositoryGuard:
    """Closed-world drift and final-diff checks for one persisted coding session."""

    def repository_drift(self, session: CodingSession, *, allow_agent_changes: bool) -> set[str]:
        assert session.plan is not None and session.context is not None
        root = Path(session.workspace_root)
        current = WorkspaceInspector(root).snapshot()
        drift: set[str] = set()
        if current.branch != session.context.snapshot.branch:
            drift.add(f"branch:{current.branch}")
        if current.head != session.context.snapshot.head:
            drift.add(f"head:{current.head[:12]}")
        approved = {self._relative(root, action.target) for action in session.plan.actions}
        baseline_paths = set(session.context.snapshot.tracked_modifications) | set(
            session.context.snapshot.untracked_files
        )
        current_paths = set(current.tracked_modifications) | set(current.untracked_files)
        allowed_paths = approved if allow_agent_changes else set()
        drift.update((current_paths - allowed_paths) ^ (baseline_paths - allowed_paths))
        for relative, before in session.context.baseline_fingerprints.items():
            if allow_agent_changes and relative in approved:
                continue
            if fingerprint_path(root / relative) != before:
                drift.add(relative)
        intelligence = CodingWorkspaceIntelligence(root)
        current_ignored = set(intelligence.ignored_paths())
        drift.update(current_ignored ^ set(session.context.ignored_paths))
        for relative, before in session.context.ignored_fingerprints.items():
            if fingerprint_path(root / relative) != before:
                drift.add(relative)
        expected_by_id = (
            session.target_fingerprints
            if allow_agent_changes
            else {action.action_id: action.fingerprint for action in session.plan.actions}
        )
        action_by_id = {action.action_id: action for action in session.plan.actions}
        for action_id, expected in expected_by_id.items():
            action = action_by_id[action_id]
            if fingerprint_path(Path(action.target)) != expected:
                drift.add(self._relative(root, action.target))
        return drift

    def assert_repository_state(
        self, session: CodingSession, *, allow_agent_changes: bool
    ) -> None:
        drift = self.repository_drift(session, allow_agent_changes=allow_agent_changes)
        if drift:
            raise RuntimeError(
                "repository changed outside the authorized coding state: "
                + ", ".join(sorted(drift))
            )

    def review_diff(self, session: CodingSession) -> DiffReview:
        assert session.plan is not None
        root = Path(session.workspace_root)
        unexpected = self.repository_drift(session, allow_agent_changes=True)
        changed: list[str] = []
        created: list[str] = []
        deleted: list[str] = []
        diff_parts: list[str] = []
        for action in session.plan.actions:
            target = Path(action.target)
            relative = self._relative(root, action.target)
            before = session.target_preimages.get(action.action_id)
            after = target.read_text() if target.is_file() and not target.is_symlink() else None
            if before == after:
                continue
            changed.append(relative)
            if before is None and after is not None:
                created.append(relative)
            if before is not None and after is None:
                deleted.append(relative)
            diff_parts.append(
                "".join(
                    difflib.unified_diff(
                        [] if before is None else before.splitlines(keepends=True),
                        [] if after is None else after.splitlines(keepends=True),
                        fromfile=f"a/{relative}",
                        tofile=f"b/{relative}",
                    )
                )
            )
        return DiffReview(
            changed_files=tuple(sorted(changed)),
            created_files=tuple(sorted(created)),
            deleted_files=tuple(sorted(deleted)),
            unexpected_files=tuple(sorted(unexpected)),
            unified_diff="\n".join(part for part in diff_parts if part),
            passed=not unexpected and bool(changed),
        )

    @staticmethod
    def _relative(root: Path, target: str) -> str:
        return str(Path(target).relative_to(root))
