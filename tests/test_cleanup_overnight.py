from __future__ import annotations

import json
from pathlib import Path

import pytest

from benchmarks import run_cleanup_overnight as overnight


def test_grep_symbol_excludes_definition_line(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    file = repo / "module.py"
    file.write_text(
        "def target():\n"
        "    return 1\n"
        "\n"
        "def caller():\n"
        "    return target()\n"
    )

    hits = overnight._grep_symbol(repo, "target", file, 1)

    assert hits == ["module.py:5:    return target()"]


def test_collect_track_7_emits_one_finding_per_handler(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    file = repo / "handlers.py"
    file.write_text(
        "def a():\n"
        "    try:\n"
        "        risky()\n"
        "    except ValueError:\n"
        "        return None\n"
        "\n"
        "def b():\n"
        "    try:\n"
        "        risky()\n"
        "    except RuntimeError:\n"
        "        return False\n"
    )

    findings = overnight.collect_track_7(repo, limit=None)

    assert len(findings) == 2
    assert findings[0].id == "handlers.py:handler:4"
    assert findings[1].id == "handlers.py:handler:10"
    assert findings[0].context["handler_line"] == 4
    assert findings[1].context["handler_line"] == 10


def test_track_7_high_confidence_requires_remove_for_single_handler() -> None:
    assert overnight._is_high_confidence(7, {"handlers": {"10": "REMOVE"}}) is True
    assert overnight._is_high_confidence(7, {"handlers": {"10": "KEEP", "20": "REMOVE"}}) is False
    assert overnight._is_high_confidence(7, {"handlers": {"10": "KEEP"}}) is False


def test_main_rejects_skip_baseline_without_existing_baseline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()

    monkeypatch.setattr(
        "sys.argv",
        [
            "run_cleanup_overnight.py",
            "--target",
            str(repo),
            "--runtime",
            "ollama",
            "--skip-baseline",
            "--run-tag",
            "rerun",
            "--tracks",
            "1",
        ],
    )

    with pytest.raises(SystemExit, match="baseline"):
        overnight.main()


def test_main_allows_skip_baseline_when_baseline_exists(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    baseline = repo / ".cleanup" / "rerun" / "baseline"
    baseline.mkdir(parents=True)
    (baseline / "vulture.txt").write_text("")
    (baseline / "cycles.json").write_text("[]")

    monkeypatch.setattr(overnight, "run_track", lambda *args, **kwargs: {})
    monkeypatch.setattr(overnight, "write_summary", lambda *args, **kwargs: None)

    monkeypatch.setattr(
        "sys.argv",
        [
            "run_cleanup_overnight.py",
            "--target",
            str(repo),
            "--runtime",
            "ollama",
            "--skip-baseline",
            "--run-tag",
            "rerun",
            "--tracks",
            "1,6",
        ],
    )

    overnight.main()


def test_capture_baseline_allows_vulture_findings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    for name in (
        "analytics-intelligence",
        "core-estimation",
        "bid-tracking",
        "shared-libraries",
        "web-application",
        "document-intelligence-pipeline",
    ):
        (repo / name).mkdir()

    calls = []

    def fake_run_cmd(cmd: list[str], cwd: Path, timeout: int = 300) -> tuple[int, str, str]:
        calls.append(cmd[0])
        if cmd[0] == "vulture":
            return 3, "unused function 'x' (100% confidence)", ""
        return 0, "", ""

    monkeypatch.setattr(overnight, "run_cmd", fake_run_cmd)
    monkeypatch.setattr(overnight, "detect_cycles", lambda repo: [])

    overnight.capture_baseline(repo, repo / ".cleanup" / "run")

    assert calls[:4] == ["vulture", "ruff", "pyflakes", "mypy"]


def test_capture_baseline_raises_on_vulture_tool_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "analytics-intelligence").mkdir()

    def fake_run_cmd(cmd: list[str], cwd: Path, timeout: int = 300) -> tuple[int, str, str]:
        if cmd[0] == "vulture":
            return 127, "", "vulture not found"
        return 0, "", ""

    monkeypatch.setattr(overnight, "run_cmd", fake_run_cmd)

    with pytest.raises(RuntimeError, match="vulture baseline failed"):
        overnight.capture_baseline(repo, repo / ".cleanup" / "run")
