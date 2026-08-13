from __future__ import annotations

import re
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from joist_llm.agent.coding_models import canonical_digest
from joist_llm.agent.redaction import redact_sensitive_text
from joist_llm.agent.workspace import (
    SECRET_NAMES,
    SECRET_SUFFIXES,
    WorkspaceInspector,
    WorkspaceSnapshot,
    _run_git,
    fingerprint_path,
)

_TEXT_SUFFIXES = {
    ".py",
    ".js",
    ".ts",
    ".tsx",
    ".jsx",
    ".html",
    ".css",
    ".md",
    ".toml",
    ".yaml",
    ".yml",
    ".json",
    ".txt",
    ".sh",
    ".sql",
    ".ini",
    ".cfg",
}
_STOP_WORDS = {
    "add",
    "and",
    "the",
    "that",
    "with",
    "from",
    "into",
    "inside",
    "small",
    "current",
    "active",
    "whether",
    "reports",
    "report",
    "capability",
    "feature",
    "workspace",
    "coding",
}


class FileExcerpt(BaseModel):
    model_config = ConfigDict(frozen=True)

    path: str
    content: str
    truncated: bool = False


class CodingWorkspaceContext(BaseModel):
    model_config = ConfigDict(frozen=True)

    snapshot: WorkspaceSnapshot
    base_repository_state: str
    repository_files: tuple[str, ...]
    excerpts: tuple[FileExcerpt, ...]
    preexisting_fingerprints: dict[str, str]
    baseline_fingerprints: dict[str, str] = Field(default_factory=dict)
    ignored_paths: tuple[str, ...] = ()
    ignored_fingerprints: dict[str, str] = Field(default_factory=dict)


class WorkspaceStatus(BaseModel):
    model_config = ConfigDict(frozen=True)

    workspace_root: str
    branch: str
    head: str
    is_clean: bool


class CodingWorkspaceIntelligence:
    """Git-aware, bounded, secret-safe repository discovery for coding plans."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root).expanduser().resolve()
        self.inspector = WorkspaceInspector(self.root)

    def status(self) -> WorkspaceStatus:
        snapshot = self.inspector.snapshot()
        return WorkspaceStatus(
            workspace_root=snapshot.root,
            branch=snapshot.branch,
            head=snapshot.head,
            is_clean=not bool(snapshot.status_porcelain),
        )

    def inspect(
        self, request: str, *, max_files: int = 30, max_chars: int = 12_000
    ) -> CodingWorkspaceContext:
        snapshot = self.inspector.snapshot()
        files = self.list_files()
        terms = self._terms(request)
        ranked = self._rank(files, terms)
        excerpts: list[FileExcerpt] = []
        remaining_chars = 80_000
        for relative in ranked[:max_files]:
            if remaining_chars <= 0:
                break
            excerpt = self.read(
                relative,
                terms=terms,
                max_chars=min(max_chars, remaining_chars),
            )
            if excerpt is not None:
                excerpts.append(excerpt)
                remaining_chars -= len(excerpt.content)
        dirty = set(snapshot.tracked_modifications) | set(snapshot.untracked_files)
        baseline_fingerprints = {
            relative: fingerprint_path(self.root / relative) for relative in sorted(dirty)
        }
        fingerprints = {
            relative: fingerprint
            for relative, fingerprint in baseline_fingerprints.items()
            if self._safe_relative(Path(relative))
        }
        ignored_paths = self.ignored_paths()
        ignored_fingerprints = {
            relative: fingerprint_path(self.root / relative) for relative in ignored_paths
        }
        state_payload = {
            "root": snapshot.root,
            "branch": snapshot.branch,
            "head": snapshot.head,
            "status": snapshot.status_porcelain,
            "dirty_fingerprints": baseline_fingerprints,
            "ignored_fingerprints": ignored_fingerprints,
        }
        return CodingWorkspaceContext(
            snapshot=snapshot,
            base_repository_state=canonical_digest(state_payload),
            repository_files=tuple(files),
            excerpts=tuple(excerpts),
            preexisting_fingerprints=fingerprints,
            baseline_fingerprints=baseline_fingerprints,
            ignored_paths=ignored_paths,
            ignored_fingerprints=ignored_fingerprints,
        )

    def ignored_paths(self) -> tuple[str, ...]:
        result = _run_git(
            self.root,
            "status",
            "--porcelain=v1",
            "-z",
            "--ignored=matching",
            "--untracked-files=normal",
        )
        return tuple(
            sorted(
                entry[3:]
                for entry in result.stdout.split("\0")
                if len(entry) >= 4 and entry[:2] == "!!"
            )
        )

    def list_files(self) -> list[str]:
        result = _run_git(self.root, "ls-files", "--cached", "--others", "--exclude-standard")
        paths = []
        for value in result.stdout.splitlines():
            relative = Path(value)
            if self._safe_relative(relative):
                paths.append(str(relative))
        return sorted(set(paths))

    def search(self, query: str, *, limit: int = 50) -> tuple[str, ...]:
        needle = query.casefold()
        matches: list[str] = []
        for relative in self.list_files():
            if needle in relative.casefold():
                matches.append(relative)
                if len(matches) >= limit:
                    break
                continue
            path = self.root / relative
            resolved = path.resolve()
            if (
                path.is_symlink()
                or not resolved.is_relative_to(self.root)
                or not resolved.is_file()
                or path.suffix.lower() not in _TEXT_SUFFIXES
            ):
                continue
            try:
                if needle in resolved.read_text(errors="replace")[:250_000].casefold():
                    matches.append(relative)
            except OSError:
                continue
            if len(matches) >= limit:
                break
        return tuple(matches)

    def read(
        self, relative: str, *, terms: tuple[str, ...] = (), max_chars: int = 12_000
    ) -> FileExcerpt | None:
        relative_path = Path(relative)
        if not self._safe_relative(relative_path):
            return None
        path = (self.root / relative_path).resolve()
        if not path.is_relative_to(self.root) or not path.is_file() or path.is_symlink():
            return None
        if path.suffix.lower() not in _TEXT_SUFFIXES and path.name not in {
            "Dockerfile",
            "Makefile",
            "README",
            "LICENSE",
        }:
            return None
        try:
            raw = path.read_bytes()
        except OSError:
            return None
        if b"\x00" in raw:
            return None
        text = redact_sensitive_text(raw.decode(errors="replace"))
        if len(text) <= max_chars:
            return FileExcerpt(path=str(relative_path), content=text)
        folded = text.casefold()
        positions = [folded.find(term) for term in terms if folded.find(term) >= 0]
        start = max(0, min(positions) - max_chars // 4) if positions else 0
        return FileExcerpt(
            path=str(relative_path),
            content=text[start : start + max_chars],
            truncated=True,
        )

    def _rank(self, files: list[str], terms: tuple[str, ...]) -> list[str]:
        scored: list[tuple[int, str]] = []
        for relative in files:
            path = Path(relative)
            if not self._safe_relative(path):
                continue
            folded = relative.casefold()
            score = sum(8 for term in terms if term in folded)
            if terms and path.suffix.lower() in _TEXT_SUFFIXES:
                candidate = self.root / path
                resolved = candidate.resolve()
                try:
                    content = (
                        resolved.read_text(errors="replace")[:250_000].casefold()
                        if not candidate.is_symlink()
                        and resolved.is_relative_to(self.root)
                        and resolved.is_file()
                        else ""
                    )
                except OSError:
                    content = ""
                score += sum(3 for term in terms if term in content)
            if relative.startswith("tests/"):
                score += 2
            if relative.startswith("src/"):
                score += 3
            if path.name in {"pyproject.toml", "package.json", "README.md"}:
                score += 1
            if score or path.suffix.lower() in _TEXT_SUFFIXES:
                scored.append((score, relative))
        return [relative for _, relative in sorted(scored, key=lambda item: (-item[0], item[1]))]

    @staticmethod
    def _terms(request: str) -> tuple[str, ...]:
        values = {
            token.casefold()
            for token in re.findall(r"[A-Za-z_][A-Za-z0-9_-]+", request)
            if len(token) >= 4 and token.casefold() not in _STOP_WORDS
        }
        return tuple(sorted(values))

    @staticmethod
    def _safe_relative(relative: Path) -> bool:
        if relative.is_absolute() or ".." in relative.parts:
            return False
        return not any(
            part.casefold().startswith(".env")
            or part.casefold() in SECRET_NAMES
            or Path(part).suffix.casefold() in SECRET_SUFFIXES
            or part.casefold() in {".git", ".venv", "node_modules", ".local", ".ssh"}
            for part in relative.parts
        )
