import json

import openpyxl

from joist_llm.eval.dataset import build_eval_set


def _takeoff(path, rows):
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Takeoff"
    ws.append(["Classification", "Quantity", "UOM", "Unit Price"])
    for r in rows:
        ws.append(r)
    path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(path)


def test_build_validates_dedups_and_writes(tmp_path):
    # project A: one good dimensional row + one invalid-dimension row (dropped).
    _takeoff(
        tmp_path / "2513R_a" / "takeoff.xlsx",
        [
            ['Joist spacing', 14, '16"', 2.0],   # valid dimensional unit -> kept
            ['Garbage size', 3, 'x"', 9.0],      # contains " but unparseable -> dropped
        ],
    )
    # project B: a row whose scope duplicates A's first scope -> deduped away.
    _takeoff(
        tmp_path / "2599R_b" / "takeoff.xlsx",
        [['joist spacing', 99, '16"', 5.0]],
    )

    out = tmp_path / "_derived" / "eval"
    manifest = build_eval_set(tmp_path, out)

    assert manifest["n_items"] == 1
    assert manifest["n_dropped"] == 1
    assert manifest["n_deduped"] == 1
    assert manifest["by_type"] == {"takeoff": 1}
    assert len(manifest["checksum"]) == 64

    lines = (out / "eval.jsonl").read_text().strip().splitlines()
    assert len(lines) == 1
    item = json.loads(lines[0])
    assert item["scope"] == "Joist spacing"          # first occurrence wins
    assert item["source_project"] == "2513R_a"
    assert item["unit_inches"] == 16.0               # parsed from '16"'

    saved = json.loads((out / "eval_manifest.json").read_text())
    assert saved == manifest


def test_build_is_deterministic(tmp_path):
    _takeoff(tmp_path / "2513R_a" / "t.xlsx", [['Frame wall', 10, 'LF', 4.0]])
    out = tmp_path / "_derived" / "eval"
    a = build_eval_set(tmp_path, out)
    b = build_eval_set(tmp_path, out)
    assert a["checksum"] == b["checksum"]
