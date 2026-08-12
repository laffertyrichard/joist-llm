from __future__ import annotations

import asyncio
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class CommandResult:
    argv: tuple[str, ...]
    exit_code: int | None
    stdout: str
    stderr: str
    timed_out: bool = False


class CommandRunner:
    """Runs argv-only subprocesses with output capture, timeout, and cancellation cleanup."""

    async def run(
        self,
        argv: tuple[str, ...],
        *,
        cwd: str | Path,
        timeout: float = 300,
    ) -> CommandResult:
        process = await asyncio.create_subprocess_exec(
            *argv,
            cwd=str(cwd),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            stdout, stderr = await asyncio.wait_for(process.communicate(), timeout=timeout)
        except TimeoutError:
            process.kill()
            stdout, stderr = await process.communicate()
            return CommandResult(argv, None, stdout.decode(), stderr.decode(), timed_out=True)
        except asyncio.CancelledError:
            process.kill()
            await process.communicate()
            raise
        return CommandResult(argv, process.returncode, stdout.decode(), stderr.decode())
