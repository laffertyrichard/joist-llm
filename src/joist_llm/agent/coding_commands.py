from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

from joist_llm.agent.coding_models import CodingPlan, ValidationCommand
from joist_llm.agent.policy import ApprovalLedger, AuthorizationError
from joist_llm.agent.redaction import redact_sensitive_text
from joist_llm.agent.tools import CommandResult, CommandRunner


class CommandAuthorizationError(RuntimeError):
    """A proposed validation command exceeded the approved local command policy."""


class AuthorizedCommandExecutor:
    def __init__(self, workspace_root: str | Path, runner: CommandRunner | None = None) -> None:
        self.workspace_root = Path(workspace_root).expanduser().resolve()
        self.runner = runner or CommandRunner()

    async def run(
        self,
        plan: CodingPlan,
        ledger: ApprovalLedger,
        validation: ValidationCommand,
    ) -> CommandResult:
        try:
            ledger.authorize_plan(plan)
        except AuthorizationError as exc:
            raise CommandAuthorizationError(str(exc)) from exc
        if validation not in plan.validation:
            raise CommandAuthorizationError("command is outside the approved validation manifest")
        self.validate(validation.command)
        pytest_addopts = " ".join(
            part for part in (os.environ.get("PYTEST_ADDOPTS", ""), "-p no:cacheprovider") if part
        )
        result = await self.runner.run(
            validation.command,
            cwd=self.workspace_root,
            timeout=validation.timeout_seconds,
            env={
                "PATH": self._trusted_path(),
                "LANG": os.environ.get("LANG", "C.UTF-8"),
                "PYTHONDONTWRITEBYTECODE": "1",
                "PYTEST_ADDOPTS": pytest_addopts,
                "RUFF_NO_CACHE": "1",
                "CARGO_NET_OFFLINE": "true",
                "GOPROXY": "off",
                "npm_config_offline": "true",
                "YARN_ENABLE_NETWORK": "0",
            },
            inherit_env=False,
        )
        return CommandResult(
            argv=result.argv,
            exit_code=result.exit_code,
            stdout=redact_sensitive_text(result.stdout),
            stderr=redact_sensitive_text(result.stderr),
            timed_out=result.timed_out,
        )

    @staticmethod
    def _trusted_path() -> str:
        directories = [str(Path(sys.executable).parent)]
        for executable in (
            "pytest",
            "ruff",
            "python",
            "python3",
            "uv",
            "npm",
            "pnpm",
            "yarn",
            "node",
            "cargo",
            "go",
            "git",
            "make",
        ):
            resolved = shutil.which(executable)
            if resolved:
                directory = str(Path(resolved).resolve().parent)
                if directory not in directories:
                    directories.append(directory)
        return os.pathsep.join(directories)

    @staticmethod
    def _validate_nested_tool(executable: str, lowered: tuple[str, ...]) -> None:
        safe_python_modules = {"pytest", "unittest", "compileall", "py_compile", "mypy", "ruff"}
        if executable in {"python", "python3"} and "-m" in lowered:
            index = lowered.index("-m")
            module = lowered[index + 1] if index + 1 < len(lowered) else ""
            if module not in safe_python_modules:
                raise CommandAuthorizationError("Python module is not an approved validation tool")
        if executable == "uv" and "run" in lowered:
            index = lowered.index("run") + 1
            while index < len(lowered) and lowered[index].startswith("-"):
                index += 1
            nested = lowered[index] if index < len(lowered) else ""
            if Path(nested).name not in {
                "pytest",
                "ruff",
                "python",
                "python3",
                "mypy",
                "pyright",
            }:
                raise CommandAuthorizationError("uv nested tool is not an approved validator")
            if Path(nested).name in {"python", "python3"} and "-m" in lowered[index + 1 :]:
                module_index = lowered.index("-m", index + 1)
                module = lowered[module_index + 1] if module_index + 1 < len(lowered) else ""
                if module not in safe_python_modules:
                    raise CommandAuthorizationError(
                        "Python module is not an approved validation tool"
                    )
        if executable in {"npm", "pnpm", "yarn"}:
            values = [part for part in lowered if not part.startswith("-")]
            if values and values[0] == "run":
                script = values[1] if len(values) > 1 else ""
                if not any(
                    word in script for word in ("test", "lint", "check", "build", "verify", "type")
                ):
                    raise CommandAuthorizationError("package script is not verification-oriented")

    def validate(self, argv: tuple[str, ...]) -> None:
        executable_path = Path(argv[0]).expanduser()
        executable = executable_path.name
        if os.sep in argv[0] or (os.altsep is not None and os.altsep in argv[0]):
            if ".." in executable_path.parts:
                raise CommandAuthorizationError("executable path traversal is not allowed")
            lexical = (
                executable_path
                if executable_path.is_absolute()
                else self.workspace_root / executable_path
            )
            lexical = Path(os.path.abspath(lexical))
            if not lexical.is_relative_to(self.workspace_root):
                raise CommandAuthorizationError("executable path escaped workspace root")
            resolved_executable = lexical.resolve()
            if not resolved_executable.is_relative_to(self.workspace_root):
                raise CommandAuthorizationError("executable symlink escaped workspace root")
        if executable not in {
            "pytest",
            "ruff",
            "python",
            "python3",
            "uv",
            "npm",
            "pnpm",
            "yarn",
            "node",
            "cargo",
            "go",
            "git",
            "make",
        }:
            raise CommandAuthorizationError(
                f"executable is not allowed for coding validation: {executable}"
            )
        lowered = tuple(part.casefold() for part in argv[1:])
        if executable == "git" and (
            not lowered
            or lowered[0]
            not in {
                "status",
                "diff",
                "branch",
                "rev-parse",
                "ls-files",
                "show",
            }
        ):
            raise CommandAuthorizationError("mutating Git commands are not allowed")
        if executable in {"npm", "pnpm", "yarn"}:
            allowed = {"test", "run"}
            first = next((part for part in lowered if not part.startswith("-")), "")
            if first not in allowed:
                raise CommandAuthorizationError("package mutation commands are not allowed")
        if executable == "uv":
            first = next((part for part in lowered if not part.startswith("-")), "")
            if first not in {"run"}:
                raise CommandAuthorizationError("uv may only run existing project tools")
            if "--with" in lowered or "--with-editable" in lowered:
                raise CommandAuthorizationError("uv may not resolve additional dependencies")
            if "--frozen" not in lowered and "--no-project" not in lowered:
                raise CommandAuthorizationError(
                    "uv validation must be --frozen or --no-project to prevent lockfile mutation"
                )
        inline_flags = {"-c", "--eval", "-e"}
        has_inline = any(
            part in inline_flags or any(part.startswith(f"{flag}=") for flag in inline_flags)
            for part in lowered
        )
        if has_inline and executable in {"python", "python3", "node"}:
            raise CommandAuthorizationError("inline interpreter commands are not allowed")
        if (
            executable == "uv"
            and has_inline
            and any(part in {"python", "python3", "node"} for part in lowered)
        ):
            raise CommandAuthorizationError("inline interpreter commands are not allowed")
        self._validate_nested_tool(executable, lowered)
        for part in argv[1:]:
            if "\x00" in part or "\n" in part or "\r" in part:
                raise CommandAuthorizationError(
                    "command argument contains unsafe control characters"
                )
            path_value = part.split("=", 1)[1] if "=" in part else part
            candidate = Path(path_value)
            if candidate.is_absolute():
                resolved = candidate.expanduser().resolve()
                if not resolved.is_relative_to(self.workspace_root):
                    raise CommandAuthorizationError("command path argument escaped workspace root")
            if ".." in candidate.parts:
                raise CommandAuthorizationError("command path traversal is not allowed")
            if (not part.startswith("-") or "=" in part) and not candidate.is_absolute():
                resolved_candidate = (self.workspace_root / candidate).resolve()
                if not resolved_candidate.is_relative_to(self.workspace_root):
                    raise CommandAuthorizationError(
                        "command path argument followed a scope-escaping symlink"
                    )
