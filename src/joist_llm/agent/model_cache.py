from __future__ import annotations

import hashlib
import os
import shutil
from pathlib import Path
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict


class ModelCacheError(RuntimeError):
    pass


class ModelCacheEntry(BaseModel):
    model_config = ConfigDict(frozen=True)

    model_id: str
    path: str
    disk_size: int
    runtime_memory_estimate: int | None = None
    status: Literal["complete", "partial", "busy", "unsafe"]
    classification: Literal["KEEP", "KEEP_SPECIALIST", "REMOVE_CANDIDATE", "UNKNOWN"]
    reason: str
    fingerprint: str
    active: bool = False


def _decode_model_dir(name: str) -> str | None:
    if not name.startswith("models--"):
        return None
    parts = name.split("--")[1:]
    if len(parts) < 2 or any(not p or p in {".", ".."} or "/" in p for p in parts):
        return None
    return f"{parts[0]}/{'--'.join(parts[1:])}"


def _tree_info(path: Path) -> tuple[int, str, bool, bool]:
    total = 0
    records: list[str] = []
    incomplete = False
    broken_link = False
    for current, dirs, files in os.walk(path, followlinks=False):
        current_path = Path(current)
        dirs[:] = sorted(d for d in dirs if not (current_path / d).is_symlink())
        for name in sorted(files):
            child = current_path / name
            rel = child.relative_to(path)
            if name.endswith(".incomplete") or name.endswith(".lock"):
                incomplete = True
            try:
                st = child.lstat()
            except OSError:
                broken_link = True
                records.append(f"{rel}:missing")
                continue
            if child.is_symlink():
                target = (child.parent / os.readlink(child)).resolve()
                if not target.exists() or not target.is_relative_to(path.resolve()):
                    broken_link = True
                records.append(f"{rel}:link:{os.readlink(child)}")
            else:
                total += st.st_size
                records.append(f"{rel}:{st.st_size}:{st.st_mtime_ns}")
    fingerprint = hashlib.sha256("\n".join(records).encode()).hexdigest()
    return total, fingerprint, incomplete, broken_link


class ModelCache:
    """Conservative adapter for the standard Hugging Face model-cache layout."""

    def __init__(self, root: str | Path, active_model_ids: set[str] | None = None) -> None:
        self.root = Path(root).expanduser().resolve()
        self.active_model_ids = set(active_model_ids or ())

    def scan(self) -> list[ModelCacheEntry]:
        if not self.root.exists():
            return []
        entries: list[ModelCacheEntry] = []
        for path in sorted(self.root.iterdir(), key=lambda p: p.name):
            model_id = _decode_model_dir(path.name)
            if model_id is None:
                continue
            if path.is_symlink() or not path.is_dir():
                entries.append(
                    ModelCacheEntry(
                        model_id=model_id,
                        path=str(path),
                        disk_size=0,
                        status="unsafe",
                        classification="UNKNOWN",
                        reason="cache target is not a safe directory",
                        fingerprint="unsafe",
                    )
                )
                continue
            disk_size, fingerprint, incomplete, broken_link = _tree_info(path)
            active = model_id in self.active_model_ids
            snapshots = path / "snapshots"
            usable_snapshot = snapshots.is_dir() and any(
                child.is_dir() and any(child.iterdir()) for child in snapshots.iterdir()
            )
            lock_dir = self.root / ".locks" / path.name
            busy = lock_dir.is_dir() and any(lock_dir.iterdir())
            if busy:
                status = "busy"
            elif incomplete or broken_link or not usable_snapshot:
                status = "partial"
            else:
                status = "complete"
            if active:
                classification = "KEEP"
                reason = "configured or currently active model"
            elif status == "partial":
                classification = "REMOVE_CANDIDATE"
                reason = "incomplete cache has no verified usable snapshot"
            else:
                classification = "UNKNOWN"
                reason = "insufficient role and capability evidence; retain by default"
            entries.append(
                ModelCacheEntry(
                    model_id=model_id,
                    path=str(path),
                    disk_size=disk_size,
                    status=status,
                    classification=classification,
                    reason=reason,
                    fingerprint=fingerprint,
                    active=active,
                )
            )
        return entries

    def get(self, model_id: str) -> ModelCacheEntry | None:
        return next((entry for entry in self.scan() if entry.model_id == model_id), None)

    def remove(
        self,
        model_id: str,
        *,
        expected_fingerprint: str,
        allow_partial: bool = False,
    ) -> int:
        entry = self.get(model_id)
        if entry is None:
            raise ModelCacheError(f"model cache not found: {model_id}")
        if entry.active or model_id in self.active_model_ids:
            raise ModelCacheError(f"active model cannot be removed: {model_id}")
        if entry.status in {"busy", "unsafe"}:
            raise ModelCacheError(f"model cache is {entry.status}: {model_id}")
        if entry.fingerprint != expected_fingerprint:
            raise ModelCacheError(f"model cache changed since plan: {model_id}")
        target = Path(entry.path).resolve()
        if target.parent != self.root or target.is_symlink():
            raise ModelCacheError("model cache target escaped the configured cache root")
        if entry.status == "partial":
            if not allow_partial:
                raise ModelCacheError("partial model removal requires explicit plan classification")
            quarantine = self.root / f".joist-quarantine-{uuid4().hex}"
            target.rename(quarantine)
            shutil.rmtree(quarantine)
        else:
            self._delete_healthy(model_id)
        if self.get(model_id) is not None:
            raise ModelCacheError(f"model cache still present after removal: {model_id}")
        return entry.disk_size

    def _delete_healthy(self, model_id: str) -> None:
        try:
            from huggingface_hub import scan_cache_dir
        except ImportError as exc:  # pragma: no cover - environment-dependent
            raise ModelCacheError(
                "healthy model removal requires the huggingface-hub package"
            ) from exc
        info = scan_cache_dir(self.root)
        repo = next((repo for repo in info.repos if repo.repo_id == model_id), None)
        if repo is None:
            raise ModelCacheError(f"healthy cache is not recognized by Hugging Face: {model_id}")
        hashes = tuple(revision.commit_hash for revision in repo.revisions)
        if not hashes:
            raise ModelCacheError(f"model has no deletable revisions: {model_id}")
        info.delete_revisions(*hashes).execute()
