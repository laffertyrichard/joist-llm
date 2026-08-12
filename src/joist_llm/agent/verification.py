from __future__ import annotations

from pathlib import Path
from typing import Protocol

from joist_llm.agent.model_cache import ModelCache
from joist_llm.agent.models import CommandCheck, VerificationResult
from joist_llm.agent.tools import CommandRunner
from joist_llm.agent.workspace import WorkspaceInspector


class Verifier(Protocol):
    async def verify(
        self,
        workspace_root: Path,
        *,
        removed_model_ids: tuple[str, ...],
        active_model_ids: set[str],
    ) -> VerificationResult: ...


class ProjectVerifier:
    def __init__(self, cache_root: Path, runner: CommandRunner | None = None) -> None:
        self.cache_root = cache_root
        self.runner = runner or CommandRunner()

    async def verify(
        self,
        workspace_root: Path,
        *,
        removed_model_ids: tuple[str, ...],
        active_model_ids: set[str],
    ) -> VerificationResult:
        commands = (
            ("tests", ("uv", "run", "pytest", "-q", "tests/agent"), 300.0),
            (
                "lint",
                (
                    "uv",
                    "run",
                    "ruff",
                    "check",
                    "src/joist_llm/agent",
                    "src/joist_llm/endpoints/agent.py",
                    "tests/agent",
                ),
                120.0,
            ),
            ("build", ("uv", "run", "python", "-m", "compileall", "-q", "src/joist_llm"), 120.0),
        )
        checks: list[CommandCheck] = []
        for name, argv, timeout in commands:
            result = await self.runner.run(argv, cwd=workspace_root, timeout=timeout)
            output = (result.stdout + result.stderr)[-20_000:]
            checks.append(
                CommandCheck(
                    name=name,
                    command=argv,
                    exit_code=result.exit_code,
                    passed=result.exit_code == 0 and not result.timed_out,
                    output=output,
                    timed_out=result.timed_out,
                )
            )
        cache = ModelCache(self.cache_root, active_model_ids=active_model_ids)
        inventory = {entry.model_id: entry for entry in cache.scan()}
        removed_absent = all(model_id not in inventory for model_id in removed_model_ids)
        active_present = all(model_id in inventory for model_id in active_model_ids if "/" in model_id)
        model_passed = removed_absent and active_present
        status = WorkspaceInspector(workspace_root).snapshot().status_porcelain
        passed = all(check.passed for check in checks) and model_passed
        return VerificationResult(
            checks=tuple(checks),
            model_rescan_passed=model_passed,
            git_status=status,
            passed=passed,
        )
