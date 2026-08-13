import subprocess
from pathlib import Path

from joist_llm.agent.coding_workspace import CodingWorkspaceIntelligence


def test_coding_workspace_intelligence_is_targeted_and_secret_safe(tmp_path: Path):
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True)
    (repo / "status.py").write_text("def workspace_status():\n    return 'clean'\n")
    (repo / "test_status.py").write_text("def test_workspace_status(): pass\n")
    (repo / ".env.local").write_text("SECRET=never-read\n")
    subprocess.run(["git", "add", "status.py", "test_status.py"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-qm", "initial"], cwd=repo, check=True)

    context = CodingWorkspaceIntelligence(repo).inspect("Add workspace status and tests")

    assert context.snapshot.root == str(repo.resolve())
    assert "status.py" in context.repository_files
    assert ".env.local" not in context.repository_files
    assert {item.path for item in context.excerpts} >= {"status.py", "test_status.py"}
    assert all("never-read" not in item.content for item in context.excerpts)


def test_workspace_status_reports_root_branch_and_dirty_state(tmp_path: Path):
    repo = tmp_path / "status-repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True)
    (repo / "tracked.py").write_text("clean\n")
    subprocess.run(["git", "add", "tracked.py"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-qm", "initial"], cwd=repo, check=True)
    clean_status = CodingWorkspaceIntelligence(repo).status()
    (repo / "untracked.txt").write_text("dirty\n")

    status = CodingWorkspaceIntelligence(repo).status()

    assert clean_status.is_clean is True
    assert status.workspace_root == str(repo.resolve())
    assert status.branch in {"main", "master"}
    assert len(status.head) == 40
    assert status.is_clean is False


def test_workspace_search_and_ranking_do_not_follow_tracked_symlinks(tmp_path: Path):
    repo = tmp_path / "repo-link"
    repo.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True)
    outside = tmp_path / "outside.txt"
    outside.write_text("external-sentinel-value\n")
    (repo / "notes.txt").symlink_to(outside)
    (repo / "safe.py").write_text("SAFE = True\n")
    subprocess.run(["git", "add", "notes.txt", "safe.py"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-qm", "initial"], cwd=repo, check=True)

    intelligence = CodingWorkspaceIntelligence(repo)
    context = intelligence.inspect("external sentinel value")

    assert "notes.txt" not in intelligence.search("external-sentinel-value")
    assert all("external-sentinel-value" not in item.content for item in context.excerpts)


def test_workspace_excerpts_redact_embedded_credentials(tmp_path):
    repo = tmp_path / "repo-secrets"
    repo.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    (repo / "config.py").write_text('OPENAI_API_KEY = "sk-abcdefghijklmnopqrstuv"\nSAFE = True\n')
    subprocess.run(["git", "add", "config.py"], cwd=repo, check=True)

    excerpt = CodingWorkspaceIntelligence(repo).read("config.py")

    assert excerpt is not None
    assert "sk-abcdefghijklmnopqrstuv" not in excerpt.content
    assert "[REDACTED]" in excerpt.content
    assert "SAFE = True" in excerpt.content
