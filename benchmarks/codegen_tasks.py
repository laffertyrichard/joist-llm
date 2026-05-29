"""Execution-based code-generation benchmark.

Unlike the cleanup/reasoning suites (which parse a JSON object and grade it),
codegen tasks are scored by *running the generated code against a hidden test
battery* and counting how many cases pass. Score = passed / total. This is the
only honest way to measure code generation — see docs/findings.md hard routing
line #1 ("Cleanup ≠ codegen").

Five tasks, mixed:
  - code_function          synthesize parse_dimension (string -> inches)
  - code_bugfix            fix planted bugs in calculate_takeoff
  - code_refactor          rewrite validate_submittal with Pydantic (behavior + AST)
  - code_studs             count_studs — off-by-one on-center spacing
  - code_schedule_overlap  occupied_days — inclusive interval union

Every task ships a known-good REFERENCE implementation. `validate_references()`
runs each reference through its own battery; all must score 1.0 before any
model score is trustworthy (guards against a wrong gold mis-scoring everyone).

Each task's driver imports the candidate as a module in a subprocess under a
wall-clock timeout (generated loop code can hang), so a bad candidate can never
take the harness down with it.
"""
from __future__ import annotations

import ast
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

# Python used to execute candidate code. Prefer the project venv (has pydantic
# for the refactor task); fall back to the current interpreter.
_VENV_PY = Path(__file__).parent.parent / ".venv" / "bin" / "python"
EXEC_PYTHON = str(_VENV_PY) if _VENV_PY.exists() else sys.executable

EXEC_TIMEOUT_S = 20  # per-candidate wall-clock ceiling for the whole battery

CODE_PROMPTS = [
    "code_function",
    "code_bugfix",
    "code_refactor",
    "code_studs",
    "code_schedule_overlap",
]


# --------------------------------------------------------------------------- #
# Code extraction
# --------------------------------------------------------------------------- #
def _extract_code(text: str) -> str:
    """Pull a Python source block out of a model response.

    Handles: bare code, ```python fenced blocks, `<think>` preambles, and
    leading prose before the first import/def. Best-effort — returns "" only
    when there's nothing usable.
    """
    if not text:
        return ""
    # Drop reasoning blocks (qwen3/abliterated style and moonshot ◁think▷).
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    text = re.sub(r"◁think▷.*?◁/think▷", "", text, flags=re.DOTALL)

    # Prefer the largest fenced code block if any fences are present.
    fences = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL)
    if fences:
        return max(fences, key=len).strip()

    # No fences: trim leading prose up to the first plausible code line.
    lines = text.splitlines()
    for i, line in enumerate(lines):
        if re.match(r"^\s*(import |from |def |class |@|async def )", line):
            return "\n".join(lines[i:]).strip()
    return text.strip()


# --------------------------------------------------------------------------- #
# Subprocess test runner
# --------------------------------------------------------------------------- #
def _run_battery(code: str, driver: str) -> dict:
    """Write candidate code + a driver to a temp dir, run the driver, parse result.

    The driver prints a single line `RESULT {json}` with passed/total. Anything
    else (timeout, crash, no RESULT line) scores 0/total_hint.
    """
    with tempfile.TemporaryDirectory() as td:
        cand_path = Path(td) / "cand.py"
        drv_path = Path(td) / "driver.py"
        cand_path.write_text(code)
        drv_path.write_text(driver)
        try:
            proc = subprocess.run(
                [EXEC_PYTHON, str(drv_path), str(cand_path)],
                capture_output=True,
                text=True,
                timeout=EXEC_TIMEOUT_S,
                cwd=td,
            )
        except subprocess.TimeoutExpired:
            return {"passed": 0, "total": None, "error": "timeout"}

        out = proc.stdout
        for line in reversed(out.splitlines()):
            if line.startswith("RESULT "):
                try:
                    return json.loads(line[len("RESULT "):])
                except json.JSONDecodeError:
                    break
        return {
            "passed": 0,
            "total": None,
            "error": (proc.stderr or out or "no RESULT line")[-300:],
        }


# Shared driver header/footer. Per-task `tests` source is spliced in. Each test
# is a zero-arg function that raises on failure; surviving the call = pass.
_DRIVER_HEAD = """\
import json, importlib.util, sys, math
_spec = importlib.util.spec_from_file_location("cand", sys.argv[1])
cand = importlib.util.module_from_spec(_spec)
def _approx(a, b, tol=1e-6):
    return abs(float(a) - float(b)) <= tol
try:
    _spec.loader.exec_module(cand)
except Exception as e:
    print("RESULT " + json.dumps({"passed": 0, "total": _TOTAL, "import_error": repr(e)[:200]}))
    sys.exit(0)
"""

_DRIVER_TAIL = """
_passed = 0
for _t in TESTS:
    try:
        _t()
        _passed += 1
    except Exception:
        pass
print("RESULT " + json.dumps({"passed": _passed, "total": len(TESTS)}))
"""


def _driver(tests_src: str, total: int) -> str:
    return f"_TOTAL = {total}\n" + _DRIVER_HEAD + tests_src + _DRIVER_TAIL


# --------------------------------------------------------------------------- #
# Task: code_function — parse_dimension
# --------------------------------------------------------------------------- #
_REF_PARSE_DIMENSION = '''\
import re
def parse_dimension(s):
    s = s.strip().lower()
    if not s:
        raise ValueError("empty")
    m = re.fullmatch(r"([0-9]*\\.?[0-9]+)\\s*mm", s)
    if m:
        return float(m.group(1)) / 25.4
    m = re.fullmatch(r"([0-9]*\\.?[0-9]+)\\s*(?:'|ft)\\s*[-\\s]?\\s*([0-9]*\\.?[0-9]+)\\s*(?:\\"|in)", s)
    if m:
        return float(m.group(1)) * 12 + float(m.group(2))
    m = re.fullmatch(r"([0-9]*\\.?[0-9]+)\\s*(?:'|ft)", s)
    if m:
        return float(m.group(1)) * 12
    m = re.fullmatch(r"([0-9]*\\.?[0-9]+)\\s*(?:\\"|in)", s)
    if m:
        return float(m.group(1))
    raise ValueError("unparseable: " + s)
'''

_TESTS_PARSE_DIMENSION = r'''
def _raises(fn):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError("expected ValueError")

TESTS = [
    lambda: (_ for _ in ()).throw(AssertionError) if not _approx(cand.parse_dimension("12'-6\""), 150.0) else None,
    lambda: None if _approx(cand.parse_dimension("12ft 6in"), 150.0) else (_ for _ in ()).throw(AssertionError),
    lambda: None if _approx(cand.parse_dimension("12.5'"), 150.0) else (_ for _ in ()).throw(AssertionError),
    lambda: None if _approx(cand.parse_dimension("150mm"), 150.0 / 25.4) else (_ for _ in ()).throw(AssertionError),
    lambda: None if _approx(cand.parse_dimension("6\""), 6.0) else (_ for _ in ()).throw(AssertionError),
    lambda: None if _approx(cand.parse_dimension("6in"), 6.0) else (_ for _ in ()).throw(AssertionError),
    lambda: _raises(lambda: cand.parse_dimension("abc")),
]
'''


# --------------------------------------------------------------------------- #
# Task: code_bugfix — calculate_takeoff
# Only the unambiguous, docstring-inferable outputs are asserted (sqft floor =
# area, baseboard accumulation across rooms, wall regression). stud_count is
# deliberately NOT scored — the buggy source's `baseboard / 16` has no formula
# in the docstring, so testing it would be unfair (advisor note #2/#3).
# --------------------------------------------------------------------------- #
_REF_TAKEOFF = '''\
def calculate_takeoff(rooms):
    total_floor = 0
    total_wall = 0
    total_baseboard = 0
    total_studs = 0
    for room in rooms:
        length = room["length_ft"]
        width = room["width_ft"]
        height = room["height_ft"]
        floor = length * width
        wall = 2 * (length * height) + 2 * (width * height)
        baseboard = 2 * length + 2 * width
        studs = baseboard / 16
        total_floor += floor
        total_wall += wall
        total_baseboard += baseboard
        total_studs += studs
    return {
        "total_sqft_floor": total_floor,
        "total_sqft_wall": total_wall,
        "total_linear_ft_baseboard": total_baseboard,
        "stud_count": int(total_studs),
    }
'''

_TESTS_TAKEOFF = r'''
_ROOMS2 = [
    {"name": "A", "length_ft": 10, "width_ft": 12, "height_ft": 8},
    {"name": "B", "length_ft": 20, "width_ft": 15, "height_ft": 9},
]
_ROOMS1 = [{"name": "A", "length_ft": 10, "width_ft": 12, "height_ft": 8}]

def _t_floor_multi():
    r = cand.calculate_takeoff(_ROOMS2)
    assert _approx(r["total_sqft_floor"], 420.0), r["total_sqft_floor"]

def _t_floor_single():
    r = cand.calculate_takeoff(_ROOMS1)
    assert _approx(r["total_sqft_floor"], 120.0), r["total_sqft_floor"]

def _t_baseboard_multi():
    r = cand.calculate_takeoff(_ROOMS2)
    assert _approx(r["total_linear_ft_baseboard"], 114.0), r["total_linear_ft_baseboard"]

def _t_wall_multi():
    r = cand.calculate_takeoff(_ROOMS2)
    assert _approx(r["total_sqft_wall"], 982.0), r["total_sqft_wall"]

TESTS = [_t_floor_multi, _t_floor_single, _t_baseboard_multi, _t_wall_multi]
'''


# --------------------------------------------------------------------------- #
# Task: code_refactor — validate_submittal -> Pydantic
# Behavior battery checks valid/invalid verdicts (not exact error strings).
# Pydantic usage is an AST check on the source (scored separately, 30%).
# --------------------------------------------------------------------------- #
_REF_VALIDATE_SUBMITTAL = '''\
from pydantic import BaseModel, field_validator, ValidationError

class Item(BaseModel):
    product: str
    quantity: float
    unit: str
    @field_validator("quantity")
    @classmethod
    def _q(cls, v):
        if v <= 0:
            raise ValueError("quantity must be positive")
        return v
    @field_validator("unit")
    @classmethod
    def _u(cls, v):
        if v not in ("ea", "lf", "sf", "cy", "ton", "bag"):
            raise ValueError("bad unit")
        return v

class Submittal(BaseModel):
    project_name: str
    submitter: str
    items: list[Item]
    @field_validator("project_name")
    @classmethod
    def _p(cls, v):
        if len(v) == 0:
            raise ValueError("required")
        return v
    @field_validator("items")
    @classmethod
    def _i(cls, v):
        if len(v) == 0:
            raise ValueError("at least one item")
        return v

def validate_submittal(data):
    try:
        Submittal(**data)
    except (ValidationError, ValueError, TypeError) as e:
        return {"valid": False, "errors": [str(e)]}
    return {"valid": True, "data": data}
'''

_TESTS_VALIDATE_SUBMITTAL = r'''
def _valid_flag(result):
    # Accept dict-style or attribute-style return objects.
    if isinstance(result, dict):
        return result["valid"]
    return getattr(result, "valid")

_GOOD = {
    "project_name": "Tower A",
    "submitter": "GC Inc",
    "items": [{"product": "rebar", "quantity": 50, "unit": "ton"}],
}
def _mut(**over):
    import copy
    d = copy.deepcopy(_GOOD)
    d.update(over)
    return d

TESTS = [
    lambda: None if _valid_flag(cand.validate_submittal(_GOOD)) is True else (_ for _ in ()).throw(AssertionError),
    lambda: None if _valid_flag(cand.validate_submittal(_mut(project_name=""))) is False else (_ for _ in ()).throw(AssertionError),
    lambda: None if _valid_flag(cand.validate_submittal({k: v for k, v in _GOOD.items() if k != "project_name"})) is False else (_ for _ in ()).throw(AssertionError),
    lambda: None if _valid_flag(cand.validate_submittal(_mut(items=[]))) is False else (_ for _ in ()).throw(AssertionError),
    lambda: None if _valid_flag(cand.validate_submittal(_mut(items=[{"product": "x", "quantity": -3, "unit": "ea"}]))) is False else (_ for _ in ()).throw(AssertionError),
    lambda: None if _valid_flag(cand.validate_submittal(_mut(items=[{"product": "x", "quantity": 5, "unit": "zzz"}]))) is False else (_ for _ in ()).throw(AssertionError),
    lambda: None if _valid_flag(cand.validate_submittal(_mut(items=[{"product": "a", "quantity": 1, "unit": "ea"}, {"product": "b", "quantity": 2, "unit": "lf"}]))) is True else (_ for _ in ()).throw(AssertionError),
]
'''


# --------------------------------------------------------------------------- #
# Task: code_studs — count_studs (off-by-one on-center)
# --------------------------------------------------------------------------- #
_REF_COUNT_STUDS = '''\
import math
def count_studs(wall_length_ft, spacing_in=16.0):
    if wall_length_ft <= 0 or spacing_in <= 0:
        raise ValueError("invalid dimensions")
    length_in = wall_length_ft * 12.0
    n = math.floor(length_in / spacing_in) + 1
    if length_in % spacing_in != 0:
        n += 1
    return int(n)
'''

_TESTS_COUNT_STUDS = r'''
def _raises(fn):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError("expected ValueError")

TESTS = [
    lambda: None if cand.count_studs(8) == 7 else (_ for _ in ()).throw(AssertionError),
    lambda: None if cand.count_studs(10) == 9 else (_ for _ in ()).throw(AssertionError),
    lambda: None if cand.count_studs(1) == 2 else (_ for _ in ()).throw(AssertionError),
    lambda: None if cand.count_studs(4, 16) == 4 else (_ for _ in ()).throw(AssertionError),
    lambda: None if cand.count_studs(12, 24) == 7 else (_ for _ in ()).throw(AssertionError),
    lambda: _raises(lambda: cand.count_studs(0)),
    lambda: _raises(lambda: cand.count_studs(-5)),
    lambda: _raises(lambda: cand.count_studs(8, 0)),
]
'''


# --------------------------------------------------------------------------- #
# Task: code_schedule_overlap — occupied_days (inclusive interval union)
# --------------------------------------------------------------------------- #
_REF_OCCUPIED_DAYS = '''\
def occupied_days(intervals):
    days = set()
    for s, e in intervals:
        if s > e:
            raise ValueError("invalid interval")
        for d in range(s, e + 1):
            days.add(d)
    return len(days)
'''

_TESTS_OCCUPIED_DAYS = r'''
def _raises(fn):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError("expected ValueError")

TESTS = [
    lambda: None if cand.occupied_days([]) == 0 else (_ for _ in ()).throw(AssertionError),
    lambda: None if cand.occupied_days([(3, 5)]) == 3 else (_ for _ in ()).throw(AssertionError),
    lambda: None if cand.occupied_days([(1, 2), (4, 5)]) == 4 else (_ for _ in ()).throw(AssertionError),
    lambda: None if cand.occupied_days([(1, 3), (3, 5)]) == 5 else (_ for _ in ()).throw(AssertionError),
    lambda: None if cand.occupied_days([(1, 10), (2, 3)]) == 10 else (_ for _ in ()).throw(AssertionError),
    lambda: None if cand.occupied_days([(5, 6), (1, 2), (3, 4)]) == 6 else (_ for _ in ()).throw(AssertionError),
    lambda: None if cand.occupied_days([(1, 2), (2, 3)]) == 3 else (_ for _ in ()).throw(AssertionError),
    lambda: None if cand.occupied_days([(-2, 0)]) == 3 else (_ for _ in ()).throw(AssertionError),
    lambda: None if cand.occupied_days([(0, 0)]) == 1 else (_ for _ in ()).throw(AssertionError),
    lambda: _raises(lambda: cand.occupied_days([(5, 1)])),
]
'''


# --------------------------------------------------------------------------- #
# Task registry
# --------------------------------------------------------------------------- #
TASKS = {
    "code_function": {
        "target": "parse_dimension",
        "reference": _REF_PARSE_DIMENSION,
        "tests": _TESTS_PARSE_DIMENSION,
        "total": 7,
    },
    "code_bugfix": {
        "target": "calculate_takeoff",
        "reference": _REF_TAKEOFF,
        "tests": _TESTS_TAKEOFF,
        "total": 4,
    },
    "code_refactor": {
        "target": "validate_submittal",
        "reference": _REF_VALIDATE_SUBMITTAL,
        "tests": _TESTS_VALIDATE_SUBMITTAL,
        "total": 7,
        "pydantic_required": True,  # 70% behavior + 30% AST pydantic check
    },
    "code_studs": {
        "target": "count_studs",
        "reference": _REF_COUNT_STUDS,
        "tests": _TESTS_COUNT_STUDS,
        "total": 8,
    },
    "code_schedule_overlap": {
        "target": "occupied_days",
        "reference": _REF_OCCUPIED_DAYS,
        "tests": _TESTS_OCCUPIED_DAYS,
        "total": 10,
    },
}


def _uses_pydantic(code: str) -> bool:
    """AST/import check that the source actually imports & references Pydantic."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return bool(re.search(r"\bpydantic\b", code)) and "BaseModel" in code
    imports_pydantic = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports_pydantic |= any(a.name.split(".")[0] == "pydantic" for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            imports_pydantic |= (node.module or "").split(".")[0] == "pydantic"
    return imports_pydantic and "BaseModel" in code


def score_codegen(prompt_name: str, response_text: str) -> dict:
    """Score one codegen response by executing it against the hidden battery.

    Returns: score (0..1), format_ok, correct, plus detail (passed/total, etc.).
    """
    task = TASKS[prompt_name]
    code = _extract_code(response_text)
    if not code or task["target"] not in code:
        return {
            "score": 0.0, "format_ok": False, "correct": False,
            "passed": 0, "total": task["total"], "note": "no usable code / target missing",
        }

    driver = _driver(task["tests"], task["total"])
    res = _run_battery(code, driver)
    total = res.get("total") or task["total"]
    passed = res.get("passed", 0)
    behavior = passed / total if total else 0.0

    detail = {"passed": passed, "total": total}
    if res.get("error"):
        detail["error"] = res["error"]
    if res.get("import_error"):
        detail["import_error"] = res["import_error"]
    format_ok = "import_error" not in res and res.get("error") != "timeout"

    if task.get("pydantic_required"):
        pyd = _uses_pydantic(code)
        detail["uses_pydantic"] = pyd
        score = 0.7 * behavior + 0.3 * (1.0 if pyd else 0.0)
        correct = behavior == 1.0 and pyd
    else:
        score = behavior
        correct = behavior == 1.0

    return {
        "score": score, "format_ok": format_ok, "correct": correct, **detail,
    }


CODEGEN_SCORERS = {name: name for name in CODE_PROMPTS}  # name-keyed; runner calls score_codegen


def validate_references() -> int:
    """Run every reference impl through its own battery. Returns # of failures."""
    failures = 0
    for name, task in TASKS.items():
        r = score_codegen(name, task["reference"])
        ok = r["correct"]
        status = "PASS" if ok else "FAIL"
        print(f"  [{status}] {name:24} {r['passed']}/{r['total']} "
              f"score={r['score']:.3f}"
              + (f"  pyd={r.get('uses_pydantic')}" if "uses_pydantic" in r else "")
              + (f"  ERR={r.get('error') or r.get('import_error')}" if not ok else ""))
        if not ok:
            failures += 1
    return failures


if __name__ == "__main__":
    print(f"Validating reference implementations (exec python: {EXEC_PYTHON})...")
    n = validate_references()
    print(f"\n{'ALL REFERENCES PASS' if n == 0 else f'{n} REFERENCE(S) FAILED'}")
    sys.exit(1 if n else 0)
