"""Overnight 7-track cleanup assessment runner (read-only).

Enumerates findings per track, asks the winner model to classify each,
writes per-track assessment + flagged files + baseline snapshots + summary.

Never commits code changes. Target repo artifacts go to
`<target>/.cleanup/<run-tag>/`.

Default runtime is MLX (Qwen3-30B-A3B-Instruct-2507-4bit): ties the Ollama
qwen2.5-coder:32b winner on accuracy (0.965) with 7/7 JSON-format compliance
and runs ~5-6× faster on M-series Apple Silicon. `--runtime ollama` falls back
to the previous qwen2.5-coder:32b path. See `docs/findings.md` →
"Cleanup-Suite Benchmark (2026-04-24)" for the matrix.

Usage:
    python benchmarks/run_cleanup_overnight.py                    # full run (MLX default)
    python benchmarks/run_cleanup_overnight.py --limit 3          # smoke test per track
    python benchmarks/run_cleanup_overnight.py --tracks 1,2,5,7   # subset
    python benchmarks/run_cleanup_overnight.py --runtime ollama   # fallback backend
    python benchmarks/run_cleanup_overnight.py --model mlx-community/Qwen2.5-Coder-32B-Instruct-4bit
"""
from __future__ import annotations

import argparse
import ast
import json
import subprocess
import sys
import time
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from benchmarks.run_benchmarks import _extract_json_object, run_single_benchmark_native
from benchmarks.run_cleanup_mlx import (
    QWEN3_SYSTEM,
    run_prompt_streaming,
    start_server as start_mlx_server,
    stop_server as stop_mlx_server,
    wait_for_server as wait_for_mlx_server,
)

DEFAULT_TARGET = Path("/Users/mccully/projects/mccully-construction-suite")
DEFAULT_MLX_MODEL = "mlx-community/Qwen3-30B-A3B-Instruct-2507-4bit"
DEFAULT_OLLAMA_MODEL = "qwen2.5-coder:32b"
DEFAULT_MLX_PORT = 8765
PROMPTS_DIR = Path(__file__).parent / "prompts"

EXCLUDE_DIRS = {
    ".venv",
    "venv",
    "node_modules",
    "__pycache__",
    ".git",
    ".claude",  # worktrees contain duplicate copies of the repo
    "worktrees",
    "archive",
    "graphify-out",
    ".cleanup",
    ".playwright-mcp",
    "data",
    "docs",
    "tests",  # exclude tests from slop/dead-code passes; track-7 error handling still covers them
}

TRACK_NAMES = {
    1: "dead-code",
    2: "slop",
    3: "dedup",
    4: "type-consolidation",
    5: "type-strengthening",
    6: "cycles",
    7: "error-handling",
}


@dataclass
class Finding:
    track: int
    id: str
    prompt: str
    context: dict = field(default_factory=dict)


@dataclass
class FindingResult:
    finding_id: str
    track: int
    verdict: str
    raw_response: str
    parsed: dict | None
    ttft_ms: float
    total_ms: float
    error: str = ""


def log(msg: str) -> None:
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


def iter_py_files(root: Path, *, include_tests: bool = False) -> list[Path]:
    out = []
    for p in root.rglob("*.py"):
        rel_parts = p.relative_to(root).parts
        parts = set(rel_parts)
        if parts & EXCLUDE_DIRS:
            continue
        if not include_tests and any(
            part.startswith("test_") or part == "tests" for part in rel_parts
        ):
            continue
        out.append(p)
    return out


def run_cmd(cmd: list[str], cwd: Path, timeout: int = 300) -> tuple[int, str, str]:
    try:
        r = subprocess.run(
            cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout
        )
        return r.returncode, r.stdout, r.stderr
    except subprocess.TimeoutExpired:
        return 124, "", f"timeout after {timeout}s"
    except FileNotFoundError as e:
        return 127, "", str(e)


# ---------------------------------------------------------------------------
# Baseline capture
# ---------------------------------------------------------------------------


def capture_baseline(repo: Path, out_dir: Path) -> None:
    base = out_dir / "baseline"
    base.mkdir(parents=True, exist_ok=True)

    log("Capturing baseline: vulture, ruff, mypy, pyflakes")

    py_dirs = []
    for d in ("analytics-intelligence", "core-estimation", "bid-tracking", "shared-libraries", "web-application", "document-intelligence-pipeline"):
        p = repo / d
        if p.exists():
            py_dirs.append(str(p))

    # vulture
    excl = ",".join(EXCLUDE_DIRS | {"migrations"})
    rc, out, err = run_cmd(
        ["vulture", "--min-confidence", "70", "--exclude", excl, *py_dirs],
        repo,
        timeout=600,
    )
    (base / "vulture.txt").write_text(out + ("\n---STDERR---\n" + err if err else ""))
    if rc not in (0, 3):
        raise RuntimeError(f"vulture baseline failed with rc={rc}: {err or out}")

    # ruff
    rc, out, err = run_cmd(["ruff", "check", *py_dirs], repo, timeout=300)
    (base / "ruff.txt").write_text(out + ("\n---STDERR---\n" + err if err else ""))

    # pyflakes
    rc, out, err = run_cmd(["pyflakes", *py_dirs], repo, timeout=300)
    (base / "pyflakes.txt").write_text(out + ("\n---STDERR---\n" + err if err else ""))

    # mypy (informational — may be red)
    rc, out, err = run_cmd(
        ["mypy", "--config-file", "mypy.ini", "--no-error-summary", *py_dirs],
        repo,
        timeout=900,
    )
    (base / "mypy.txt").write_text(out + ("\n---STDERR---\n" + err if err else ""))

    # Cycle detection output (from our AST analyzer)
    cycles = detect_cycles(repo)
    (base / "cycles.json").write_text(json.dumps(cycles, indent=2))

    log(f"Baseline saved to {base}")


# ---------------------------------------------------------------------------
# AST-based cycle detector (replaces pydeps)
# ---------------------------------------------------------------------------


def _module_name_for(file: Path, repo: Path) -> str:
    rel = file.relative_to(repo).with_suffix("")
    parts = list(rel.parts)
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def _collect_imports(file: Path) -> set[str]:
    try:
        tree = ast.parse(file.read_text(encoding="utf-8", errors="ignore"))
    except (SyntaxError, UnicodeDecodeError):
        return set()
    imports = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                imports.add(node.module)
    return imports


def detect_cycles(repo: Path) -> list[dict]:
    """Detect cycles by walking each service's `src/` tree (hyphenated service dirs aren't valid module names).

    Returns list of {"service_root": <path>, "cycle": [module_names]}.
    """
    service_roots: list[Path] = []
    for top in repo.iterdir():
        if not top.is_dir():
            continue
        if top.name in EXCLUDE_DIRS or top.name.startswith("."):
            continue
        src = top / "src"
        if src.exists() and src.is_dir():
            service_roots.append(src)
        else:
            # Whole service as flat package (root has __init__.py)
            if (top / "__init__.py").exists():
                service_roots.append(top)
    if not service_roots:
        service_roots = [repo]

    all_cycles: list[dict] = []
    for root in service_roots:
        files = iter_py_files(root)
        name_to_file: dict[str, Path] = {}
        for f in files:
            rel = f.relative_to(root).with_suffix("")
            parts = list(rel.parts)
            if parts and parts[-1] == "__init__":
                parts = parts[:-1]
            if not parts:
                continue
            name_to_file[".".join(parts)] = f

        all_module_names = set(name_to_file.keys())
        graph: dict[str, set[str]] = defaultdict(set)
        for mod, file in name_to_file.items():
            for imp in _collect_imports(file):
                candidates = {imp}
                tmp = imp
                while "." in tmp:
                    tmp = tmp.rsplit(".", 1)[0]
                    candidates.add(tmp)
                for h in candidates & all_module_names:
                    if h != mod:
                        graph[mod].add(h)

        seen_cycles: set[tuple[str, ...]] = set()

        def dfs(node: str, path: list[str], visiting: set[str]):
            if node in visiting:
                idx = path.index(node)
                cycle = path[idx:]
                mn = min(cycle)
                rotated = tuple(cycle[cycle.index(mn) :] + cycle[: cycle.index(mn)])
                if rotated not in seen_cycles:
                    seen_cycles.add(rotated)
                    all_cycles.append({"service_root": str(root), "cycle": list(rotated)})
                return
            if len(path) > 12:
                return
            visiting.add(node)
            path.append(node)
            for nxt in graph.get(node, ()):
                dfs(nxt, path, visiting)
            path.pop()
            visiting.discard(node)

        for start in list(graph):
            dfs(start, [], set())
            if len(all_cycles) > 200:
                break

    return all_cycles


# ---------------------------------------------------------------------------
# Track enumerators
# ---------------------------------------------------------------------------


def _read_func_body(file: Path, lineno: int, max_lines: int = 60) -> str:
    try:
        text = file.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return ""
    lines = text.splitlines()
    start = max(0, lineno - 1)
    return "\n".join(lines[start : start + max_lines])


def _grep_symbol(repo: Path, symbol: str, definition_file: Path, definition_line: int) -> list[str]:
    """Return up to 10 grep hits for a symbol, excluding the definition line."""
    rc, out, _ = run_cmd(
        ["rg", "-n", "-w", "--type", "py", "--max-count", "20", symbol, str(repo)],
        repo,
        timeout=30,
    )
    hits = []
    for line in out.splitlines()[:30]:
        rel_line = line.replace(str(repo) + "/", "")
        prefix = f"{definition_file.relative_to(repo)}:{definition_line}:"
        if rel_line.startswith(prefix):
            continue
        hits.append(rel_line)
    return hits


def collect_track_1(repo: Path, out_dir: Path, limit: int | None) -> list[Finding]:
    vulture_out = (out_dir / "baseline" / "vulture.txt").read_text()
    findings: list[Finding] = []
    template = (PROMPTS_DIR / "cleanup_dead_code.txt").read_text()

    for i, line in enumerate(vulture_out.splitlines()):
        if limit is not None and len(findings) >= limit:
            break
        if ":" not in line or "unused" not in line:
            continue
        try:
            loc, rest = line.split(":", 1)
            lineno_s, desc = rest.strip().split(":", 1) if rest.count(":") else ("0", rest)
            lineno = int(lineno_s.strip())
        except (ValueError, IndexError):
            continue
        raw_path = Path(loc.strip())
        file = raw_path if raw_path.is_absolute() else (repo / raw_path)
        if not file.exists():
            continue
        desc = desc.strip()
        # Extract symbol name from desc like "unused function 'foo' (90% confidence)"
        import re

        m = re.search(r"'([^']+)'", desc)
        if not m:
            continue
        symbol = m.group(1)
        body = _read_func_body(file, lineno, max_lines=40)
        grep = _grep_symbol(repo, symbol, file, lineno)
        rel = file.relative_to(repo)

        prompt = template.replace(
            "analytics-intelligence/src/eda/stats.py",
            str(rel),
        )
        # Replace the hardcoded code + grep block with this finding's data
        prompt_parts = prompt.split("---")
        if len(prompt_parts) >= 3:
            middle = (
                f"\nFILE: {rel}\n\n```python\n{body}\n```\n\n"
                f"GREP RESULTS for `{symbol}` across the entire repo (up to 20 hits):\n```\n"
                + "\n".join(grep) +
                "\n```\n\nThe definition is at line "
                + str(lineno)
                + f". Static analysis tool (vulture) reported: {desc}\n"
            )
            prompt = prompt_parts[0] + "---" + middle + "---" + prompt_parts[-1]

        findings.append(
            Finding(
                track=1,
                id=f"{rel}:{lineno}:{symbol}",
                prompt=prompt,
                context={"file": str(rel), "line": lineno, "symbol": symbol, "vulture_desc": desc},
            )
        )
    return findings


SLOP_MARKERS = (
    "TODO",
    "FIXME",
    "XXX",
    "HACK",
    "raise NotImplementedError",
    "return None  # stub",
    "Previously",
    "Changed to fix",
    "Removed for",
    "except (ImportError, Exception)",
    "except Exception:",
    "# type: ignore",
)


def collect_track_2(repo: Path, limit: int | None) -> list[Finding]:
    template_top = (
        "You are auditing code for Track 2 (Deprecated Code & AI Slop) of the 7-track cleanup protocol.\n\n"
        "Identify which numbered lines below are AI slop or low-value legacy artifacts to REMOVE. Slop includes:\n"
        "- Narrating comments that restate what the code does\n"
        "- History-narration comments (# Previously we..., # Changed to fix bug X)\n"
        "- Commented-out code blocks\n"
        "- Redundant docstrings that restate the signature\n"
        "- Stub functions that were never implemented (raise NotImplementedError with no TODO issue link)\n"
        "- Overly-broad bare `except Exception:` handlers with no logging that silently swallow\n\n"
        "A comment stays only if a new engineer would be confused without it, and it explains WHY.\n\n"
        "---\n"
    )
    template_bottom = (
        "\n---\n\nReturn ONLY a single JSON object. No markdown, no code fences, no commentary. The JSON must match exactly:\n"
        '{"slop_lines": [<line numbers of slop>], "reason": "<≤25 words>"}\n'
    )

    findings: list[Finding] = []
    for file in iter_py_files(repo):
        if limit is not None and len(findings) >= limit:
            break
        try:
            text = file.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        if not any(m in text for m in SLOP_MARKERS):
            continue
        lines = text.splitlines()
        if not lines:
            continue
        # Chunk files over 250 lines
        chunks = []
        for i in range(0, len(lines), 250):
            chunks.append((i + 1, lines[i : i + 250]))
        rel = file.relative_to(repo)
        for chunk_start, chunk_lines in chunks:
            numbered = "\n".join(
                f"{chunk_start + idx}  {line}" for idx, line in enumerate(chunk_lines)
            )
            body = f"FILE: {rel} (lines {chunk_start}-{chunk_start + len(chunk_lines) - 1})\n\n```\n{numbered}\n```"
            prompt = template_top + body + template_bottom
            findings.append(
                Finding(
                    track=2,
                    id=f"{rel}:{chunk_start}",
                    prompt=prompt,
                    context={"file": str(rel), "chunk_start": chunk_start, "chunk_len": len(chunk_lines)},
                )
            )
            if limit is not None and len(findings) >= limit:
                break
    return findings


def collect_track_3(repo: Path, limit: int | None) -> list[Finding]:
    """Find function pairs with identical names defined in different files."""
    template = (PROMPTS_DIR / "cleanup_dedup_judgment.txt").read_text()
    name_to_defs: dict[str, list[tuple[Path, int, str]]] = defaultdict(list)

    for file in iter_py_files(repo):
        try:
            tree = ast.parse(file.read_text(encoding="utf-8", errors="ignore"))
        except (SyntaxError, UnicodeDecodeError):
            continue
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if node.name.startswith("_") or node.name in {"__init__", "__repr__", "__str__"}:
                    continue
                try:
                    body = ast.unparse(node)
                except Exception:
                    continue
                if len(body) < 100 or len(body) > 2000:
                    continue
                name_to_defs[node.name].append((file, node.lineno, body))

    findings: list[Finding] = []
    for name, defs in name_to_defs.items():
        if limit is not None and len(findings) >= limit:
            break
        if len(defs) < 2:
            continue
        for i in range(len(defs)):
            for j in range(i + 1, len(defs)):
                if limit is not None and len(findings) >= limit:
                    break
                fa, la, ba = defs[i]
                fb, lb, bb = defs[j]
                if fa == fb:
                    continue
                rel_a = fa.relative_to(repo)
                rel_b = fb.relative_to(repo)
                prompt_parts = template.split("---")
                if len(prompt_parts) >= 3:
                    middle = (
                        f"\nFUNCTION A — {rel_a}:{la}\n\n```python\n{ba[:1200]}\n```\n\n"
                        f"FUNCTION B — {rel_b}:{lb}\n\n```python\n{bb[:1200]}\n```\n"
                    )
                    prompt = prompt_parts[0] + "---" + middle + "---" + prompt_parts[-1]
                else:
                    prompt = template
                findings.append(
                    Finding(
                        track=3,
                        id=f"{name}:{rel_a}:{la}~{rel_b}:{lb}",
                        prompt=prompt,
                        context={"name": name, "a": f"{rel_a}:{la}", "b": f"{rel_b}:{lb}"},
                    )
                )
    return findings


def collect_track_4(repo: Path, limit: int | None) -> list[Finding]:
    """Find Pydantic/dataclass pairs with the same class name across files."""
    template = (PROMPTS_DIR / "cleanup_type_consolidation.txt").read_text()
    name_to_classes: dict[str, list[tuple[Path, int, str]]] = defaultdict(list)

    for file in iter_py_files(repo):
        try:
            src = file.read_text(encoding="utf-8", errors="ignore")
            tree = ast.parse(src)
        except (SyntaxError, UnicodeDecodeError):
            continue
        for node in ast.walk(tree):
            if not isinstance(node, ast.ClassDef):
                continue
            # Filter to Pydantic / dataclass / TypedDict / NamedTuple
            is_model = False
            for base in node.bases:
                try:
                    base_src = ast.unparse(base)
                except Exception:
                    continue
                if any(k in base_src for k in ("BaseModel", "TypedDict", "NamedTuple")):
                    is_model = True
                    break
            for dec in node.decorator_list:
                try:
                    dec_src = ast.unparse(dec)
                except Exception:
                    continue
                if "dataclass" in dec_src:
                    is_model = True
                    break
            if not is_model:
                continue
            try:
                class_src = ast.unparse(node)
            except Exception:
                continue
            if len(class_src) > 3000:
                continue
            name_to_classes[node.name].append((file, node.lineno, class_src))

    findings: list[Finding] = []
    for name, defs in name_to_classes.items():
        if limit is not None and len(findings) >= limit:
            break
        if len(defs) < 2:
            continue
        for i in range(len(defs)):
            for j in range(i + 1, len(defs)):
                if limit is not None and len(findings) >= limit:
                    break
                fa, la, sa = defs[i]
                fb, lb, sb = defs[j]
                rel_a = fa.relative_to(repo)
                rel_b = fb.relative_to(repo)
                prompt = (
                    template.replace("{{FILE_A}}", str(rel_a))
                    .replace("{{CLASS_A}}", sa)
                    .replace("{{FILE_B}}", str(rel_b))
                    .replace("{{CLASS_B}}", sb)
                )
                findings.append(
                    Finding(
                        track=4,
                        id=f"{name}:{rel_a}:{la}~{rel_b}:{lb}",
                        prompt=prompt,
                        context={"name": name, "a": f"{rel_a}:{la}", "b": f"{rel_b}:{lb}"},
                    )
                )
    return findings


def collect_track_5(repo: Path, limit: int | None) -> list[Finding]:
    """Find function signatures with Any or dict[str, Any] and their callers."""
    template = (PROMPTS_DIR / "cleanup_type_inference.txt").read_text()
    findings: list[Finding] = []

    import re

    patterns = [
        re.compile(r"def\s+(\w+)\s*\([^)]*dict\[str,\s*Any\][^)]*\)"),
        re.compile(r"def\s+(\w+)\s*\([^)]*:\s*Any[\s,=\)]"),
        re.compile(r"def\s+(\w+)\s*\([^)]*\)\s*->\s*dict\[str,\s*Any\]"),
    ]

    for file in iter_py_files(repo):
        if limit is not None and len(findings) >= limit:
            break
        try:
            src = file.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        for ln, line in enumerate(src.splitlines(), 1):
            if limit is not None and len(findings) >= limit:
                break
            if "Any" not in line:
                continue
            m = None
            for p in patterns:
                m = p.search(line)
                if m:
                    break
            if not m:
                continue
            fn_name = m.group(1)
            if fn_name.startswith("_"):
                continue
            body = _read_func_body(file, ln, max_lines=30)
            grep = _grep_symbol(repo, fn_name, file, ln)[:6]
            rel = file.relative_to(repo)
            prompt = (
                "You are auditing code for Track 5 (Type Strengthening) of the 7-track cleanup protocol.\n\n"
                "The function below uses `Any` or `dict[str, Any]`. Inspect the call sites — if the correct type is derivable from concrete usage, propose a TypedDict. "
                "If the correct type is NOT derivable, return FLAG — do NOT invent fields that aren't evidenced by callers.\n\n"
                "Rule: if you cannot see the full schema from callers, FLAG the site rather than guessing. If a fix requires adding a cast to make typecheck pass, the type was wrong.\n\n"
                "---\n"
                f"DEFINITION — {rel}:{ln}\n\n```python\n{body}\n```\n\n"
                f"GREP HITS for `{fn_name}` (up to 6):\n```\n" + "\n".join(grep) + "\n```\n"
                "---\n\n"
                "Return ONLY a single JSON object. No markdown, no code fences, no commentary. The JSON must match exactly:\n"
                '{"verdict": "STRENGTHEN" | "FLAG", "inferred_fields": ["field", ...], "reason": "<≤25 words>"}\n\n'
                "If verdict is FLAG, `inferred_fields` should be []. If STRENGTHEN, list keys observed in call sites."
            )
            findings.append(
                Finding(
                    track=5,
                    id=f"{rel}:{ln}:{fn_name}",
                    prompt=prompt,
                    context={"file": str(rel), "line": ln, "symbol": fn_name},
                )
            )
    return findings


def collect_track_6(repo: Path, out_dir: Path, limit: int | None) -> list[Finding]:
    template = (PROMPTS_DIR / "cleanup_cycle_break.txt").read_text()
    cycles_path = out_dir / "baseline" / "cycles.json"
    if not cycles_path.exists():
        return []
    cycles = json.loads(cycles_path.read_text())

    findings: list[Finding] = []
    for entry in cycles:
        if limit is not None and len(findings) >= limit:
            break
        cycle = entry.get("cycle") if isinstance(entry, dict) else entry
        service_root = Path(entry["service_root"]) if isinstance(entry, dict) else repo
        if not cycle or len(cycle) != 2:
            continue
        a_name, b_name = cycle
        a_path = _module_path_for(service_root, a_name)
        b_path = _module_path_for(service_root, b_name)
        if not a_path or not b_path:
            continue
        a_imports = _collect_imports(a_path)
        b_imports = _collect_imports(b_path)
        a_src = a_path.read_text(encoding="utf-8", errors="ignore")[:2500]
        b_src = b_path.read_text(encoding="utf-8", errors="ignore")[:2500]

        prompt = (
            template.replace("{{CYCLE_PATH}}", " -> ".join(cycle) + " -> " + cycle[0])
            .replace("{{MODULE_A}}", a_name)
            .replace("{{A_IMPORTS}}", ", ".join(sorted(a_imports)[:10]))
            .replace("{{A_USES_FROM_B}}", "(see source)")
            .replace("{{MODULE_A_EXCERPT}}", a_src)
            .replace("{{MODULE_B}}", b_name)
            .replace("{{B_IMPORTS}}", ", ".join(sorted(b_imports)[:10]))
            .replace("{{B_USES_FROM_A}}", "(see source)")
            .replace("{{MODULE_B_EXCERPT}}", b_src)
        )
        findings.append(
            Finding(
                track=6,
                id=f"cycle:{a_name}~{b_name}",
                prompt=prompt,
                context={"cycle": cycle},
            )
        )
    return findings


def _module_path_for(repo: Path, module_name: str) -> Path | None:
    candidate = repo / (module_name.replace(".", "/") + ".py")
    if candidate.exists():
        return candidate
    candidate = repo / module_name.replace(".", "/") / "__init__.py"
    if candidate.exists():
        return candidate
    return None


def collect_track_7(repo: Path, limit: int | None) -> list[Finding]:
    """Scan files with try/except blocks. Send each handler as its own prompt."""
    template_top = (
        "You are auditing code for Track 7 (Error Handling Cleanup) of the 7-track cleanup protocol.\n\n"
        "For each handler (identified by its starting line number), classify as REMOVE or KEEP:\n"
        "- REMOVE: silently swallows (empty catch or log-nothing), falls back to defaults that mask real failures, or log-and-rethrow\n"
        "- KEEP: real boundary — recovery with documented fallback, resource cleanup, user-facing translation, explicit best-effort with a WHY-comment\n\n"
        "When unsure whether a swallow is intentional: KEEP. Un-swallowing a deliberate best-effort call can turn a healthy warning into a production crash.\n\n"
        "---\n"
    )
    template_bottom = (
        "\n---\n\n"
        "Return ONLY a single JSON object mapping each handler's start-line (as a string key) to REMOVE or KEEP plus a short overall reason:\n"
        '{"handlers": {"<lineno>": "REMOVE" | "KEEP", ...}, "reason": "<≤30 words>"}\n'
    )
    findings: list[Finding] = []

    for file in iter_py_files(repo):
        if limit is not None and len(findings) >= limit:
            break
        try:
            src = file.read_text(encoding="utf-8", errors="ignore")
            tree = ast.parse(src)
        except (SyntaxError, UnicodeDecodeError):
            continue
        handlers = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Try):
                for h in node.handlers:
                    handlers.append(h)
        if not handlers:
            continue
        lines = src.splitlines()
        rel = file.relative_to(repo)
        for h in handlers:
            if limit is not None and len(findings) >= limit:
                break
            start = max(0, h.lineno - 3)
            end = min(len(lines), (h.end_lineno or h.lineno + 10) + 1)
            block = "\n".join(
                f"{start + idx + 1}  {line}" for idx, line in enumerate(lines[start:end])
            )
            body = f"FILE: {rel}\n\n# Handler at line {h.lineno}\n{block}"
            prompt = template_top + body + template_bottom
            findings.append(
                Finding(
                    track=7,
                    id=f"{rel}:handler:{h.lineno}",
                    prompt=prompt,
                    context={"file": str(rel), "handler_line": h.lineno},
                )
            )
    return findings


TRACK_COLLECTORS = {
    1: lambda repo, out, limit: collect_track_1(repo, out, limit),
    2: lambda repo, out, limit: collect_track_2(repo, limit),
    3: lambda repo, out, limit: collect_track_3(repo, limit),
    4: lambda repo, out, limit: collect_track_4(repo, limit),
    5: lambda repo, out, limit: collect_track_5(repo, limit),
    6: lambda repo, out, limit: collect_track_6(repo, out, limit),
    7: lambda repo, out, limit: collect_track_7(repo, limit),
}


# ---------------------------------------------------------------------------
# Model invocation + track execution
# ---------------------------------------------------------------------------


def ask_model(
    model: str,
    prompt: str,
    *,
    runtime: str = "mlx",
    port: int = DEFAULT_MLX_PORT,
    max_tokens: int = 1024,
) -> FindingResult:
    uses_think = "qwen3" in model.lower()
    if runtime == "mlx":
        system = QWEN3_SYSTEM if uses_think else None
        raw = run_prompt_streaming(
            model,
            "cleanup",
            prompt,
            port=port,
            system_prompt=system,
            max_tokens=max_tokens,
        )
        response_text = raw["response"]
        ttft_ms = raw["ttft_ms"]
        total_ms = raw["total_ms"]
        error = raw["error"]
    else:
        system = (
            "/no_think You must return ONLY a single JSON object. No explanation, no markdown."
            if uses_think
            else None
        )
        r = run_single_benchmark_native(
            model,
            prompt_name="cleanup",
            prompt_text=prompt,
            think=False if uses_think else None,
            system_prompt=system,
        )
        response_text = r.response
        ttft_ms = r.time_to_first_token_ms
        total_ms = r.total_time_ms
        error = r.error

    parsed = _extract_json_object(response_text)
    verdict = ""
    if parsed:
        for key in ("verdict", "slop_lines", "handlers"):
            if key in parsed:
                verdict = str(parsed.get(key))
                break
    return FindingResult(
        finding_id="",
        track=0,
        verdict=verdict,
        raw_response=response_text,
        parsed=parsed,
        ttft_ms=ttft_ms,
        total_ms=total_ms,
        error=error,
    )


def run_track(
    track: int,
    findings: list[Finding],
    model: str,
    out_dir: Path,
    *,
    runtime: str = "mlx",
    port: int = DEFAULT_MLX_PORT,
    max_tokens: int = 1024,
) -> dict:
    track_name = TRACK_NAMES[track]
    log(f"Track {track} ({track_name}): {len(findings)} findings")

    raw_results: list[dict] = []
    high: list[dict] = []
    flagged: list[dict] = []

    for i, f in enumerate(findings, 1):
        log(f"  [{i}/{len(findings)}] {f.id[:90]}")
        res = ask_model(model, f.prompt, runtime=runtime, port=port, max_tokens=max_tokens)
        res.finding_id = f.id
        res.track = track

        row = {
            "id": f.id,
            "context": f.context,
            "verdict": res.verdict,
            "parsed": res.parsed,
            "raw_response": res.raw_response,
            "ttft_ms": res.ttft_ms,
            "total_ms": res.total_ms,
            "error": res.error,
        }
        raw_results.append(row)

        is_high = _is_high_confidence(track, res.parsed)
        if is_high and not res.error:
            high.append(row)
        else:
            flagged.append(row)

    _write_track_artifacts(track, out_dir, raw_results, high, flagged)
    return {
        "track": track,
        "name": track_name,
        "total": len(findings),
        "high": len(high),
        "flagged": len(flagged),
        "format_errors": sum(1 for r in raw_results if r["parsed"] is None),
    }


def _is_high_confidence(track: int, parsed: dict | None) -> bool:
    if parsed is None:
        return False
    v = str(parsed.get("verdict", "")).upper()
    if track == 1:
        return v == "HIGH_REMOVE"
    if track == 2:
        return isinstance(parsed.get("slop_lines"), list) and len(parsed["slop_lines"]) > 0
    if track == 3:
        return v == "MERGE"
    if track == 4:
        return v == "MERGE"
    if track == 5:
        return v == "STRENGTHEN" and isinstance(parsed.get("inferred_fields"), list) and parsed["inferred_fields"]
    if track == 6:
        return v == "EXTRACT" and parsed.get("extract_target")
    if track == 7:
        handlers = parsed.get("handlers", {})
        return isinstance(handlers, dict) and len(handlers) == 1 and any(
            str(val).upper() == "REMOVE" for val in handlers.values()
        )
    return False


def _validate_baseline_state(out_dir: Path, skip_baseline: bool) -> None:
    if not skip_baseline:
        return
    baseline = out_dir / "baseline"
    required = [baseline / "vulture.txt", baseline / "cycles.json"]
    missing = [p.name for p in required if not p.exists()]
    if missing:
        sys.exit(
            "Cannot use --skip-baseline without an existing baseline in "
            f"{baseline}. Missing: {', '.join(missing)}"
        )


def _write_track_artifacts(
    track: int, out_dir: Path, raw: list[dict], high: list[dict], flagged: list[dict]
) -> None:
    track_name = TRACK_NAMES[track]
    assessment = out_dir / f"track-{track}-{track_name}-assessment.md"
    flag_file = out_dir / f"track-{track}-{track_name}-flagged.md"
    raw_file = out_dir / f"track-{track}-{track_name}-raw.json"

    with assessment.open("w") as f:
        f.write(f"# Track {track} — {track_name}\n\n")
        f.write(f"Total findings: {len(raw)} | HIGH: {len(high)} | Flagged: {len(flagged)}\n\n")
        f.write("## HIGH-confidence items (model-proposed action)\n\n")
        f.write("**Do not act on these without TDD verification per `docs/cleanup-weekend-handoff.md`.**\n\n")
        if not high:
            f.write("_None._\n")
        for row in high:
            f.write(f"### {row['id']}\n\n")
            f.write(f"- Verdict: `{row['verdict']}`\n")
            f.write(f"- Reason: {row['parsed'].get('reason', '') if row['parsed'] else ''}\n")
            if row["parsed"]:
                extra = {k: v for k, v in row["parsed"].items() if k not in ("verdict", "reason")}
                if extra:
                    f.write(f"- Detail: `{json.dumps(extra)}`\n")
            f.write(f"- Context: `{json.dumps(row['context'])}`\n\n")

    with flag_file.open("w") as f:
        f.write(f"# Track {track} — {track_name} — FLAGGED for human review\n\n")
        f.write(f"{len(flagged)} items. Includes model-chose-FLAG + format errors + timeouts.\n\n")
        for row in flagged:
            f.write(f"### {row['id']}\n\n")
            f.write(f"- Context: `{json.dumps(row['context'])}`\n")
            if row["error"]:
                f.write(f"- Error: {row['error']}\n")
            elif row["parsed"]:
                f.write(f"- Verdict: `{row['verdict']}`\n")
                f.write(f"- Reason: {row['parsed'].get('reason', '')}\n")
            else:
                f.write(f"- Parse failed. Raw response:\n```\n{row.get('raw_response', '')[:300]}\n```\n")
            f.write("\n")

    raw_file.write_text(json.dumps(raw, indent=2))


def write_summary(
    out_dir: Path,
    per_track_stats: list[dict],
    elapsed_s: float,
    model: str,
    runtime: str,
) -> None:
    summary = out_dir / "SUMMARY.md"
    with summary.open("w") as f:
        f.write(f"# Cleanup overnight assessment — {datetime.now().strftime('%Y-%m-%d %H:%M')}\n\n")
        f.write(f"Runtime: `{runtime}`\n")
        f.write(f"Model: `{model}`\n")
        f.write(f"Elapsed: {elapsed_s / 60:.1f} min\n\n")
        f.write("## Per-track counts\n\n")
        f.write("| Track | Name | Total | HIGH | Flagged | Format errors |\n")
        f.write("|---|---|---|---|---|---|\n")
        for s in per_track_stats:
            f.write(
                f"| {s['track']} | {s['name']} | {s['total']} | {s['high']} | {s['flagged']} | {s['format_errors']} |\n"
            )
        f.write("\n## Next steps\n\n")
        f.write("Hand off to the weekend Claude session with `docs/cleanup-weekend-handoff.md`. Do NOT act on HIGH items without TDD verification per that document.\n")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", default=str(DEFAULT_TARGET))
    parser.add_argument(
        "--runtime",
        choices=["mlx", "ollama"],
        default="mlx",
        help="Inference backend. Default mlx (Qwen3-30B-A3B on mlx_lm.server).",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Model id. Defaults to Qwen3-30B-A3B MLX for --runtime mlx, qwen2.5-coder:32b for --runtime ollama.",
    )
    parser.add_argument(
        "--port", type=int, default=DEFAULT_MLX_PORT, help="Port for mlx_lm.server (MLX runtime only)"
    )
    parser.add_argument(
        "--max-tokens", type=int, default=1024, help="Per-finding max tokens (MLX runtime only)"
    )
    parser.add_argument(
        "--tracks", default="1,2,3,4,5,6,7", help="Comma-separated track numbers to run"
    )
    parser.add_argument(
        "--limit", type=int, default=None, help="Cap findings per track (smoke test)"
    )
    parser.add_argument(
        "--run-tag",
        default=datetime.now().strftime("%Y-%m-%d-overnight"),
        help="Subdir name under .cleanup/",
    )
    parser.add_argument("--skip-baseline", action="store_true")
    args = parser.parse_args()

    if args.model is None:
        args.model = DEFAULT_MLX_MODEL if args.runtime == "mlx" else DEFAULT_OLLAMA_MODEL

    repo = Path(args.target)
    if not repo.exists():
        sys.exit(f"Target repo not found: {repo}")

    tracks = [int(t) for t in args.tracks.split(",") if t.strip()]
    for t in tracks:
        if t not in TRACK_COLLECTORS:
            sys.exit(f"Unknown track: {t}")

    out_dir = repo / ".cleanup" / args.run_tag
    out_dir.mkdir(parents=True, exist_ok=True)
    _validate_baseline_state(out_dir, args.skip_baseline)

    log(f"Target repo: {repo}")
    log(f"Runtime: {args.runtime}")
    log(f"Model: {args.model}")
    log(f"Tracks: {tracks}")
    log(f"Output: {out_dir}")
    if args.limit is not None:
        log(f"LIMIT: {args.limit} findings per track (smoke test)")

    t_start = time.time()

    if not args.skip_baseline:
        capture_baseline(repo, out_dir)

    mlx_proc = None
    if args.runtime == "mlx":
        server_log_dir = out_dir / "mlx-server-logs"
        server_log_dir.mkdir(parents=True, exist_ok=True)
        server_log = server_log_dir / f"server-{args.model.split('/')[-1]}.log"
        log(f"Starting mlx_lm.server for {args.model} on :{args.port} (log: {server_log})")
        mlx_proc = start_mlx_server(args.model, args.port, server_log)
        if not wait_for_mlx_server(args.port, timeout_s=240):
            stop_mlx_server(mlx_proc)
            sys.exit(f"mlx_lm.server failed to become ready — see {server_log}")
        log("mlx_lm.server ready")

    per_track: list[dict] = []
    try:
        for track in tracks:
            try:
                findings = TRACK_COLLECTORS[track](repo, out_dir, args.limit)
            except Exception as e:
                log(f"Track {track} enumeration failed: {e}")
                per_track.append(
                    {"track": track, "name": TRACK_NAMES[track], "total": 0, "high": 0, "flagged": 0, "format_errors": 0}
                )
                continue
            if not findings:
                log(f"Track {track} ({TRACK_NAMES[track]}): 0 findings — skipping")
                per_track.append(
                    {"track": track, "name": TRACK_NAMES[track], "total": 0, "high": 0, "flagged": 0, "format_errors": 0}
                )
                continue
            try:
                stats = run_track(
                    track,
                    findings,
                    args.model,
                    out_dir,
                    runtime=args.runtime,
                    port=args.port,
                    max_tokens=args.max_tokens,
                )
            except Exception as e:
                log(f"Track {track} execution failed: {e}")
                stats = {
                    "track": track,
                    "name": TRACK_NAMES[track],
                    "total": len(findings),
                    "high": 0,
                    "flagged": 0,
                    "format_errors": 0,
                    "error": str(e),
                }
            per_track.append(stats)
    finally:
        if mlx_proc is not None:
            log("Stopping mlx_lm.server")
            stop_mlx_server(mlx_proc)

    elapsed = time.time() - t_start
    write_summary(out_dir, per_track, elapsed, args.model, args.runtime)
    log(f"Done. Summary: {out_dir / 'SUMMARY.md'}")


if __name__ == "__main__":
    main()
