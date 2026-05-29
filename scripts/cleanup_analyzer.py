#!/usr/bin/env python3
"""Overnight 7-track read-only analysis driver.

Runs static analysis tools against a target service, pipes findings through
local LLMs (native Ollama API, `think:false` for qwen3), and writes
`.cleanup/track-N-{raw.txt,assessment.json,flagged.json}` plus SUMMARY.md.

No code edits. Idempotent per track — delete a track's outputs to re-run it.
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

OLLAMA = "http://localhost:11434"

MODEL_MISTRAL = "mistral-small:24b"
MODEL_QWEN3 = "qwen3:30b-a3b"
MODEL_SMALL = "qwen2.5:7b"

TRACK_MODEL: dict[int, str] = {
    1: MODEL_MISTRAL,
    2: MODEL_QWEN3,
    3: MODEL_QWEN3,
    4: MODEL_MISTRAL,
    5: MODEL_QWEN3,
    6: MODEL_MISTRAL,
    7: MODEL_QWEN3,
}

TRACK_NAMES: dict[int, str] = {
    1: "Dead Code Removal",
    2: "Deprecated Code & AI Slop",
    3: "Deduplication",
    4: "Type Consolidation",
    5: "Type Strengthening",
    6: "Circular Dependencies",
    7: "Error Handling Cleanup",
}

CHUNK_CHARS = 4_000  # ~1.3k tokens input; keeps each call bounded
MAX_OUTPUT_TOKENS = 5_000
PER_TRACK_TIMEOUT_S = 90 * 60
OLLAMA_TIMEOUT_S = 10 * 60  # single request

SYSTEM_PROMPT = """You are a senior engineer doing a strict, conservative code review.
Respond ONLY with a JSON object matching the schema specified. No prose outside the JSON.
No markdown fences. No preamble. No summary after.

For every finding, assign a confidence tier:
  HIGH   — obvious, reversible, no plausible hidden coupling. Safe to act on.
  MEDIUM — likely correct but non-trivial blast radius. Needs human verification.
  LOW    — framework convention, legitimate boundary, or test-setup idiom. DO NOT act on.
           LOW is NOT a weaker MEDIUM — it is an explicit "keep as-is, this is intentional."

USE ALL THREE TIERS. A run with zero LOWs means you failed to recognize framework
conventions. A run where every MEDIUM has the identical rationale means you parroted
the prompt instead of reasoning.

Rules:
1. ONE output finding per ONE input line. DO NOT aggregate multiple inputs into a
   single per-file summary. Every finding MUST carry a concrete line number from the
   input (never null unless the input itself lacks one).
2. Write a SPECIFIC rationale for each finding that references what the symbol is
   (method, variable, import, class) and why THIS one lands in its tier. Do not reuse
   the same rationale string across findings.
3. When the symbol name is a framework convention, classify LOW and say which
   framework invokes it.

Every finding MUST include: file, line, finding, confidence, rationale,
verification_needed, suggested_action.
"""

TRACK_GUIDANCE: dict[int, str] = {
    1: """Track 1 — Dead Code.
Input: vulture output for a Python codebase (FastAPI microservice). Each input line has
the form `path:line: <unused thing> '<name>' (<conf>% confidence)`. Emit ONE finding
per input line with the exact line number.

Classify LOW (framework / test idiom — keep as-is, do not remove) for any of these:
  - Middleware `dispatch` method on a Starlette/FastAPI BaseHTTPMiddleware subclass
    (framework invokes it by convention, not by static reference)
  - pytest hooks: `pytest_addoption`, `pytest_configure`, `pytest_collection_modifyitems`,
    `pytest_runtest_*`, `pytest_sessionstart`, `conftest`-level `pytest_*` functions
  - pytest fixtures defined in conftest.py (resolved by name from test signatures;
    vulture cannot see this reference)
  - Mock-object attribute assignments: `mock.return_value = ...`, `mock.side_effect = ...`,
    `mock.some_attr = ...` — the assignment IS the side effect, not dead code
  - Pydantic `@validator` / `@field_validator` / `@model_validator` decorated methods
    (invoked by Pydantic by name)
  - SQLAlchemy event listeners, Alembic migration `upgrade`/`downgrade` functions
  - FastAPI route handlers decorated with `@app.get/@router.post/...` (the decorator
    is the registration; vulture often flags the handler as unused)
  - Python magic methods (`__init_subclass__`, `__post_init__`, `__set_name__`, etc.)
  - Click/Typer command functions decorated with `@click.command` / `@app.command`

Classify MEDIUM for non-framework symbols where removal is likely safe but a dynamic
reference is possible (reflection, config-driven imports, plugin registries, internal
API consumed elsewhere in the repo, entry_points).

Classify HIGH for: unused local variables inside a function body, unused imports at
module top level, unused assignments that are clearly dead (no dynamic mechanism can
reach them). These are the safest removals.

If vulture reports <60% confidence AND the symbol isn't obviously framework-convention,
default to MEDIUM.""",
    2: """Track 2 — Deprecated Code & AI Slop.
Input: grep hits for TODO/FIXME/NotImplementedError/commented-out blocks/history comments.
A stub is HIGH only if it is CLEARLY unused and has no backward-compatibility role.
Comments narrating history ('// Previously...', '# Changed to fix...') are HIGH to remove.
Real best-effort swallows with intent are NOT slop — classify LOW or MEDIUM.""",
    3: """Track 3 — Deduplication.
Input: jscpd clone groups (or grep-detected similar blocks).
Two blocks should merge ONLY if: same failure mode AND shared semantic invariant AND
a future change to one site would correctly apply to the other. Otherwise flag, do not
recommend merging. Surface-level DRY creates worse coupling than duplication.""",
    4: """Track 4 — Type Consolidation.
Input: Pydantic/dataclass class definitions with matching or near-matching names.
Consolidation is HIGH only if the types are structurally identical. If fields have
drifted, classify MEDIUM or LOW and call out the drift. Never recommend widening or
narrowing fields silently.""",
    5: """Track 5 — Type Strengthening.
Input: occurrences of Any, dict[str, Any], untyped args, # type: ignore.
Recommend a specific type ONLY if derivable from usage in callers/fixtures.
Legitimate boundaries where Any is correct: JSON parse points before validation, IPC,
reflection, generic container internals. Classify those LOW (do not strengthen).
If a fix would require a cast, do not recommend it.""",
    6: """Track 6 — Circular Dependencies.
Input: import cycle listing.
A break is HIGH only if the shared primitive can be moved mechanically to a neutral
module (no new abstraction, no behavior change). If breaking the cycle requires design
judgment, classify MEDIUM or LOW.""",
    7: """Track 7 — Error Handling.
Input: try/except blocks and bare excepts.
HIGH to remove: demonstrably swallowing (no recovery, no logging that isn't duplicated
at a higher boundary), log-and-rethrow patterns. Classify MEDIUM or LOW if the handler
MIGHT be intentional best-effort (telemetry, cache writes, optional instrumentation) —
un-swallowing those can turn warnings into production crashes.""",
}

RESPONSE_SCHEMA = """{
  "findings": [
    {
      "file": "path/to/file.py",
      "line": 42,
      "finding": "short description of the issue",
      "confidence": "HIGH|MEDIUM|LOW",
      "rationale": "why this classification",
      "verification_needed": "what a human should check",
      "suggested_action": "remove | merge | consolidate | strengthen | break_cycle | unswallow | keep | flag_only"
    }
  ]
}"""


@dataclass
class RunConfig:
    repo_root: Path
    target_rel: str  # e.g. "core-estimation"
    out_dir: Path
    excludes: list[str]
    tracks: list[int]
    dry_run: bool = False

    @property
    def target_abs(self) -> Path:
        return self.repo_root / self.target_rel


@dataclass
class TrackResult:
    track: int
    started_at: float
    ended_at: float = 0.0
    findings: int = 0
    high: int = 0
    medium: int = 0
    low: int = 0
    errors: list[str] = field(default_factory=list)


# ---------- Ollama client ----------

def ollama_generate(model: str, prompt: str, *, think: bool | None = None) -> str:
    """Hit /api/generate and return the concatenated response string."""
    payload: dict = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "format": "json",  # enforces JSON grammar — model stops cleanly at root close
        "options": {
            "temperature": 0.1,
            "num_ctx": 8192,
            "num_predict": MAX_OUTPUT_TOKENS,
        },
    }
    if think is not None:
        payload["think"] = think
    data = json.dumps(payload).encode()
    req = urllib.request.Request(
        f"{OLLAMA}/api/generate",
        data=data,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=OLLAMA_TIMEOUT_S) as resp:
        body = json.loads(resp.read())
    return body.get("response", "")


def call_model(track: int, user_prompt: str) -> dict:
    model = TRACK_MODEL[track]
    think = False if model.startswith("qwen3") else None
    full_prompt = (
        f"{SYSTEM_PROMPT}\n\n"
        f"{TRACK_GUIDANCE[track]}\n\n"
        f"Response JSON schema:\n{RESPONSE_SCHEMA}\n\n"
        f"Findings to classify:\n{user_prompt}\n\n"
        f"Respond with ONLY the JSON object."
    )
    raw = ollama_generate(model, full_prompt, think=think)
    return parse_json_response(raw)


def parse_json_response(raw: str) -> dict:
    """Robust-ish JSON extraction — handles models that wrap in fences or add prose."""
    raw = raw.strip()
    # Strip ```json ... ``` fences if present
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw, re.DOTALL)
    if m:
        raw = m.group(1)
    # Find first { and last } as a last resort
    start = raw.find("{")
    end = raw.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError(f"no JSON object in response: {raw[:200]!r}")
    blob = raw[start : end + 1]
    try:
        return json.loads(blob)
    except json.JSONDecodeError as e:
        # Try stripping trailing commas
        cleaned = re.sub(r",(\s*[\]}])", r"\1", blob)
        return json.loads(cleaned)


def chunk_text(text: str, size: int = CHUNK_CHARS) -> list[str]:
    """Split on newlines, accumulate into size-bounded chunks."""
    lines = text.splitlines(keepends=True)
    out: list[str] = []
    buf: list[str] = []
    n = 0
    for line in lines:
        if n + len(line) > size and buf:
            out.append("".join(buf))
            buf, n = [], 0
        buf.append(line)
        n += len(line)
    if buf:
        out.append("".join(buf))
    return out


# ---------- Tool runners ----------

def sh(cmd: list[str], cwd: Path | None = None, check: bool = False) -> tuple[int, str]:
    proc = subprocess.run(
        cmd,
        cwd=cwd,
        capture_output=True,
        text=True,
        timeout=PER_TRACK_TIMEOUT_S,
    )
    if check and proc.returncode != 0:
        raise RuntimeError(
            f"{' '.join(cmd)} failed: rc={proc.returncode}, stderr={proc.stderr[:500]}"
        )
    return proc.returncode, (proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")


def run_vulture(cfg: RunConfig) -> str:
    excludes = ",".join(cfg.excludes + ["__pycache__", "*.pyc"])
    cmd = ["vulture", str(cfg.target_abs), "--min-confidence", "60", "--exclude", excludes]
    _, out = sh(cmd)
    return out


def run_grep_slop(cfg: RunConfig) -> str:
    patterns = [
        r"TODO",
        r"FIXME",
        r"XXX",
        r"HACK",
        r"NotImplementedError",
        r"^\s*pass\s*(#.*)?$",
        r"# Previously",
        r"# Changed",
        r"# Updated on \d{4}",
        r"^\s*#\s*[a-z_][a-zA-Z0-9_]*\s*\(.*\)\s*$",  # commented-out function call
    ]
    pattern = "|".join(f"({p})" for p in patterns)
    cmd = [
        "rg", "-n", "--no-heading", "-g", "!__pycache__", "-g", "!*.pyc",
        *[f"-g!{e}" for e in cfg.excludes],
        pattern, str(cfg.target_abs),
    ]
    _, out = sh(cmd)
    return out


def run_jscpd(cfg: RunConfig) -> str:
    import shutil
    if not shutil.which("jscpd"):
        return "(jscpd not installed — run `npm i -g jscpd` and re-run track 3)"
    report_dir = cfg.out_dir / "jscpd"
    report_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        "jscpd",
        "--min-lines", "10",
        "--min-tokens", "70",
        "--reporters", "json",
        "--output", str(report_dir),
        "--ignore", "**/__pycache__/**,**/*.pyc," + ",".join(f"**/{e}/**" for e in cfg.excludes),
        str(cfg.target_abs),
    ]
    _, out = sh(cmd)
    report = report_dir / "jscpd-report.json"
    if report.exists():
        return report.read_text()
    return out


def run_type_scan(cfg: RunConfig) -> str:
    """Collect Pydantic/dataclass class definitions to compare for consolidation."""
    hits: list[str] = []
    for py in cfg.target_abs.rglob("*.py"):
        if any(e in py.parts for e in cfg.excludes):
            continue
        try:
            tree = ast.parse(py.read_text(), filename=str(py))
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if not isinstance(node, ast.ClassDef):
                continue
            base_names = []
            for b in node.bases:
                if isinstance(b, ast.Name):
                    base_names.append(b.id)
                elif isinstance(b, ast.Attribute):
                    base_names.append(b.attr)
            if not base_names:
                continue
            if not any(
                n in {"BaseModel", "BaseSchema", "TypedDict", "NamedTuple"}
                or "Model" in n
                for n in base_names
            ):
                # Also catch @dataclass decorated plain classes
                decs = [
                    (d.id if isinstance(d, ast.Name) else
                     d.attr if isinstance(d, ast.Attribute) else
                     d.func.id if isinstance(d, ast.Call) and isinstance(d.func, ast.Name) else "")
                    for d in node.decorator_list
                ]
                if not any("dataclass" in d for d in decs):
                    continue
            fields = []
            for b in node.body:
                if isinstance(b, ast.AnnAssign) and isinstance(b.target, ast.Name):
                    annotation = ast.unparse(b.annotation) if b.annotation else "?"
                    fields.append(f"{b.target.id}: {annotation}")
            rel = py.relative_to(cfg.repo_root)
            hits.append(f"{rel}:{node.lineno}:class {node.name}({', '.join(base_names)}) | fields: {', '.join(fields)}")
    return "\n".join(hits)


def run_any_scan(cfg: RunConfig) -> str:
    pattern = r"\b(Any|Dict\[str,\s*Any\]|dict\[str,\s*Any\])\b|# type:\s*ignore"
    cmd = [
        "rg", "-n", "--no-heading", "-g", "!__pycache__", "-g", "!*.pyc",
        *[f"-g!{e}" for e in cfg.excludes],
        pattern, str(cfg.target_abs),
    ]
    _, out = sh(cmd)
    return out


def run_cycle_scan(cfg: RunConfig) -> str:
    """AST-based import cycle detection (no pydeps dependency)."""
    # Build module graph
    root = cfg.target_abs
    graph: dict[str, set[str]] = {}
    files: dict[str, Path] = {}
    for py in root.rglob("*.py"):
        if any(e in py.parts for e in cfg.excludes):
            continue
        mod = str(py.relative_to(root).with_suffix("")).replace("/", ".")
        files[mod] = py
        graph.setdefault(mod, set())
        try:
            tree = ast.parse(py.read_text())
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                # Only interested in intra-target imports
                target = node.module
                for candidate in graph.keys():
                    if target == candidate or target.startswith(candidate + "."):
                        graph[mod].add(candidate)
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    for candidate in graph.keys():
                        if alias.name == candidate or alias.name.startswith(candidate + "."):
                            graph[mod].add(candidate)
    # Tarjan's SCC
    cycles: list[list[str]] = []
    index_counter = [0]
    index: dict[str, int] = {}
    lowlink: dict[str, int] = {}
    stack: list[str] = []
    on_stack: set[str] = set()

    def strongconnect(v: str) -> None:
        index[v] = index_counter[0]
        lowlink[v] = index_counter[0]
        index_counter[0] += 1
        stack.append(v)
        on_stack.add(v)
        for w in graph.get(v, set()):
            if w not in index:
                strongconnect(w)
                lowlink[v] = min(lowlink[v], lowlink[w])
            elif w in on_stack:
                lowlink[v] = min(lowlink[v], index[w])
        if lowlink[v] == index[v]:
            scc: list[str] = []
            while True:
                w = stack.pop()
                on_stack.discard(w)
                scc.append(w)
                if w == v:
                    break
            if len(scc) > 1:
                cycles.append(scc)

    sys.setrecursionlimit(10_000)
    for v in list(graph.keys()):
        if v not in index:
            try:
                strongconnect(v)
            except RecursionError:
                break
    out = []
    for c in cycles:
        out.append(f"CYCLE ({len(c)} modules): {' -> '.join(c)}")
    return "\n".join(out) if out else "(no cycles detected)"


def run_except_scan(cfg: RunConfig) -> str:
    """AST-based try/except audit."""
    hits: list[str] = []
    for py in cfg.target_abs.rglob("*.py"):
        if any(e in py.parts for e in cfg.excludes):
            continue
        try:
            src = py.read_text()
            tree = ast.parse(src)
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if not isinstance(node, ast.Try):
                continue
            for h in node.handlers:
                exc_name = "bare" if h.type is None else (
                    ast.unparse(h.type) if h.type else "?"
                )
                body_src = "\n".join(ast.unparse(b) for b in h.body)
                summary = body_src.replace("\n", " ")[:120]
                rel = py.relative_to(cfg.repo_root)
                hits.append(f"{rel}:{h.lineno}: except {exc_name}: {summary}")
    return "\n".join(hits)


TRACK_RUNNERS = {
    1: run_vulture,
    2: run_grep_slop,
    3: run_jscpd,
    4: run_type_scan,
    5: run_any_scan,
    6: run_cycle_scan,
    7: run_except_scan,
}


# ---------- Orchestration ----------

def log(msg: str, log_path: Path) -> None:
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with log_path.open("a") as f:
        f.write(line + "\n")


def run_track(cfg: RunConfig, track: int, log_path: Path) -> TrackResult:
    result = TrackResult(track=track, started_at=time.time())
    name = TRACK_NAMES[track]
    log(f"Track {track} ({name}): begin, model={TRACK_MODEL[track]}", log_path)

    raw_path = cfg.out_dir / f"track-{track}-raw.txt"
    assessment_path = cfg.out_dir / f"track-{track}-assessment.json"
    flagged_path = cfg.out_dir / f"track-{track}-flagged.json"

    if assessment_path.exists():
        log(f"Track {track}: outputs exist, skipping (delete to re-run)", log_path)
        result.ended_at = time.time()
        return result

    # 1. Run tool
    try:
        raw = TRACK_RUNNERS[track](cfg)
    except Exception as e:
        log(f"Track {track}: tool error: {e}", log_path)
        result.errors.append(f"tool: {e}")
        result.ended_at = time.time()
        return result

    raw_path.write_text(raw)
    log(f"Track {track}: raw findings {len(raw)} chars written to {raw_path.name}", log_path)

    if (not raw.strip()
            or raw.strip() == "(no cycles detected)"
            or raw.startswith("(jscpd not installed")):
        assessment_path.write_text(json.dumps({"track": track, "name": name, "findings": []}, indent=2))
        flagged_path.write_text(json.dumps({"track": track, "name": name, "findings": []}, indent=2))
        log(f"Track {track}: no findings, wrote empty JSON", log_path)
        result.ended_at = time.time()
        return result

    # 2. Chunk + classify
    chunks = chunk_text(raw, CHUNK_CHARS)
    all_findings: list[dict] = []
    log(f"Track {track}: classifying {len(chunks)} chunk(s)", log_path)
    for i, chunk in enumerate(chunks, 1):
        t0 = time.time()
        try:
            resp = call_model(track, chunk)
            findings = resp.get("findings", [])
            all_findings.extend(findings)
            dt = time.time() - t0
            log(
                f"Track {track}: chunk {i}/{len(chunks)} -> {len(findings)} findings "
                f"({dt:.1f}s)",
                log_path,
            )
        except Exception as e:
            dt = time.time() - t0
            log(f"Track {track}: chunk {i}/{len(chunks)} error after {dt:.1f}s: {e}", log_path)
            result.errors.append(f"chunk {i}: {e}")

    # 3. Tally + write
    result.findings = len(all_findings)
    for f in all_findings:
        c = (f.get("confidence") or "").upper()
        if c == "HIGH":
            result.high += 1
        elif c == "MEDIUM":
            result.medium += 1
        elif c == "LOW":
            result.low += 1

    assessment = {
        "track": track,
        "name": name,
        "model": TRACK_MODEL[track],
        "total": result.findings,
        "counts": {"HIGH": result.high, "MEDIUM": result.medium, "LOW": result.low},
        "findings": all_findings,
    }
    flagged = {
        "track": track,
        "name": name,
        "findings": [
            f for f in all_findings
            if (f.get("confidence") or "").upper() in {"MEDIUM", "LOW"}
        ],
    }
    assessment_path.write_text(json.dumps(assessment, indent=2))
    flagged_path.write_text(json.dumps(flagged, indent=2))
    result.ended_at = time.time()
    log(
        f"Track {track}: done. findings={result.findings} "
        f"H={result.high} M={result.medium} L={result.low} "
        f"duration={result.ended_at - result.started_at:.0f}s",
        log_path,
    )
    return result


def write_summary(cfg: RunConfig, results: list[TrackResult]) -> None:
    path = cfg.out_dir / "SUMMARY.md"
    lines = [
        f"# Cleanup Analysis Summary — {time.strftime('%Y-%m-%d')}",
        f"",
        f"Target: `{cfg.target_rel}`",
        f"Excludes: {', '.join(cfg.excludes)}",
        f"",
        "| Track | Name | Model | Total | HIGH | MED | LOW | Duration | Errors |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in results:
        dur = f"{r.ended_at - r.started_at:.0f}s"
        errs = len(r.errors)
        lines.append(
            f"| {r.track} | {TRACK_NAMES[r.track]} | {TRACK_MODEL[r.track]} "
            f"| {r.findings} | {r.high} | {r.medium} | {r.low} | {dur} | {errs} |"
        )
    lines += [
        "",
        "## Next Steps",
        "",
        "- Review each `track-N-flagged.json` — those MEDIUM/LOW items are where human judgment is needed.",
        "- HIGH-confidence items in `track-N-assessment.json` are candidates for an edit-mode pass.",
        "- Investigate any tracks with non-zero error counts before acting on their findings.",
    ]
    path.write_text("\n".join(lines))


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--repo", default="/Users/mccully/projects/mccully-construction-suite")
    p.add_argument("--target", required=True, help="path relative to --repo, e.g. core-estimation")
    p.add_argument("--out", default=".cleanup")
    p.add_argument("--exclude", default="archive,__pycache__")
    p.add_argument("--tracks", default="1,2,3,4,5,6,7")
    args = p.parse_args()

    repo_root = Path(args.repo).resolve()
    out_dir = (repo_root / args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = RunConfig(
        repo_root=repo_root,
        target_rel=args.target,
        out_dir=out_dir,
        excludes=[e.strip() for e in args.exclude.split(",") if e.strip()],
        tracks=[int(t) for t in args.tracks.split(",")],
    )
    log_path = out_dir / "run.log"
    log(f"Cleanup analyzer starting. target={cfg.target_abs} tracks={cfg.tracks}", log_path)

    # Sanity check ollama reachable
    try:
        req = urllib.request.Request(f"{OLLAMA}/api/tags")
        urllib.request.urlopen(req, timeout=5).read()
    except Exception as e:
        log(f"FATAL: ollama unreachable at {OLLAMA}: {e}", log_path)
        return 2

    results: list[TrackResult] = []
    for track in cfg.tracks:
        t0 = time.time()
        try:
            r = run_track(cfg, track, log_path)
        except Exception as e:
            r = TrackResult(track=track, started_at=t0, ended_at=time.time(), errors=[str(e)])
            log(f"Track {track}: uncaught exception: {e}", log_path)
        results.append(r)

    write_summary(cfg, results)
    log("All tracks complete. See SUMMARY.md.", log_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
