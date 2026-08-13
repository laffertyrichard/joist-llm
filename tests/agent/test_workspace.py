import subprocess
from pathlib import Path

from joist_llm.agent.workspace import WorkspaceInspector


def _git(repo: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)


def test_workspace_snapshot_distinguishes_existing_user_changes(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "config", "user.name", "Test")
    tracked = repo / "tracked.py"
    tracked.write_text("before\n")
    _git(repo, "add", "tracked.py")
    _git(repo, "commit", "-qm", "initial")
    tracked.write_text("user edit\n")
    (repo / "artifact.log").write_text("generated\n")

    snapshot = WorkspaceInspector(repo).snapshot()

    assert snapshot.branch in {"main", "master"}
    assert "tracked.py" in snapshot.tracked_modifications
    assert "artifact.log" in snapshot.untracked_files


def test_workspace_snapshot_preserves_unquoted_paths_with_spaces(tmp_path):
    repo = tmp_path / "repo-spaces"
    repo.mkdir()
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "config", "user.name", "Test")
    (repo / "tracked file.py").write_text("before\n")
    _git(repo, "add", "tracked file.py")
    _git(repo, "commit", "-qm", "initial")
    (repo / "tracked file.py").write_text("after\n")
    (repo / "new file.py").write_text("new\n")

    snapshot = WorkspaceInspector(repo).snapshot()

    assert "tracked file.py" in snapshot.tracked_modifications
    assert "new file.py" in snapshot.untracked_files
