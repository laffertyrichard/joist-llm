from __future__ import annotations

import hashlib
import os
import subprocess
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict

SECRET_NAMES = {
    "credentials",
    "credentials.json",
    "secrets.json",
    ".netrc",
    ".npmrc",
    ".pypirc",
    "id_rsa",
    "id_ed25519",
    "auth.json",
}
SECRET_SUFFIXES = {".pem", ".key", ".p12", ".pfx"}
GENERATED_SUFFIXES = {".log", ".tmp", ".bak", ".pyc"}
GENERATED_DIRS = {"__pycache__", ".pytest_cache", ".ruff_cache", "build", "dist"}


class WorkspaceError(RuntimeError):
    pass


class WorkspaceSnapshot(BaseModel):
    model_config = ConfigDict(frozen=True)

    root: str
    branch: str
    head: str
    status_porcelain: str
    tracked_modifications: tuple[str, ...]
    untracked_files: tuple[str, ...]


class RepositoryCandidate(BaseModel):
    model_config = ConfigDict(frozen=True)

    path: str
    kind: Literal["file", "directory"]
    size: int
    reason: str
    evidence: tuple[str, ...]
    fingerprint: str


def _run_git(root: Path, *args: str) -> subprocess.CompletedProcess[str]:
    try:
        result = subprocess.run(
            ["git", *args], cwd=root, text=True, capture_output=True, timeout=30, check=False
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise WorkspaceError(f"git command failed: {exc}") from exc
    if result.returncode != 0:
        raise WorkspaceError(result.stderr.strip() or "not a Git workspace")
    return result


def _secret_like(relative: Path) -> bool:
    return any(
        part.casefold().startswith(".env")
        or part.casefold() in SECRET_NAMES
        or Path(part).suffix.lower() in SECRET_SUFFIXES
        for part in relative.parts
    )


def fingerprint_path(path: Path) -> str:
    if not path.exists() and not path.is_symlink():
        return "absent"
    digest = hashlib.sha256()
    if path.is_symlink():
        digest.update(f"symlink:{os.readlink(path)}".encode())
        return digest.hexdigest()
    if path.is_file():
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()
    for current, dirs, files in os.walk(path, followlinks=False):
        current_path = Path(current)
        dirs[:] = sorted(d for d in dirs if not (current_path / d).is_symlink())
        for name in sorted(files):
            child = current_path / name
            rel = child.relative_to(path)
            digest.update(str(rel).encode())
            if child.is_symlink():
                digest.update(f"link:{os.readlink(child)}".encode())
            else:
                try:
                    stat = child.stat()
                except OSError:
                    digest.update(b"missing")
                else:
                    digest.update(f"{stat.st_size}:{stat.st_mtime_ns}".encode())
    return digest.hexdigest()


def disk_size(path: Path) -> int:
    if path.is_file() and not path.is_symlink():
        return path.stat().st_size
    total = 0
    for current, dirs, files in os.walk(path, followlinks=False):
        current_path = Path(current)
        dirs[:] = [d for d in dirs if not (current_path / d).is_symlink()]
        for name in files:
            child = current_path / name
            if not child.is_symlink():
                try:
                    total += child.stat().st_size
                except OSError:
                    pass
    return total


class WorkspaceInspector:
    def __init__(self, root: str | Path) -> None:
        self.root = Path(root).expanduser().resolve()

    def snapshot(self) -> WorkspaceSnapshot:
        root_result = _run_git(self.root, "rev-parse", "--show-toplevel")
        git_root = Path(root_result.stdout.strip()).resolve()
        if git_root != self.root:
            raise WorkspaceError("workspace must be the repository root")
        branch = _run_git(self.root, "branch", "--show-current").stdout.strip() or "DETACHED"
        head = _run_git(self.root, "rev-parse", "HEAD").stdout.strip()
        status = _run_git(
            self.root,
            "status",
            "--porcelain=v1",
            "--untracked-files=all",
        ).stdout
        status_zero = _run_git(
            self.root,
            "status",
            "--porcelain=v1",
            "-z",
            "--untracked-files=all",
        ).stdout
        modified: list[str] = []
        untracked: list[str] = []
        entries = status_zero.split("\0")
        index = 0
        while index < len(entries):
            entry = entries[index]
            index += 1
            if len(entry) < 4:
                continue
            code, relative = entry[:2], entry[3:]
            if "R" in code or "C" in code:
                # Porcelain -z stores the destination first and the source next.
                index += 1
            if code == "??":
                untracked.append(relative)
            else:
                modified.append(relative)
        return WorkspaceSnapshot(
            root=str(self.root),
            branch=branch,
            head=head,
            status_porcelain=status,
            tracked_modifications=tuple(sorted(modified)),
            untracked_files=tuple(sorted(untracked)),
        )

    def candidates(self, snapshot: WorkspaceSnapshot) -> list[RepositoryCandidate]:
        candidates: list[RepositoryCandidate] = []
        for relative_text in snapshot.untracked_files:
            relative = Path(relative_text)
            if _secret_like(relative):
                continue
            raw_target = self.root / relative
            if raw_target.is_symlink():
                continue
            target = raw_target.resolve()
            if not target.is_relative_to(self.root) or not target.exists():
                continue
            generated = target.suffix.lower() in GENERATED_SUFFIXES or any(
                part in GENERATED_DIRS for part in relative.parts
            )
            if not generated:
                continue
            kind = "directory" if target.is_dir() else "file"
            candidates.append(
                RepositoryCandidate(
                    path=str(target),
                    kind=kind,
                    size=disk_size(target),
                    reason="untracked generated artifact with a conservative path pattern",
                    evidence=(f"git status: untracked {relative_text}",),
                    fingerprint=fingerprint_path(target),
                )
            )
        return candidates
