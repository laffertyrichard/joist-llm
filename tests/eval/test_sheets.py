import openpyxl

from joist_llm.eval.sheets import classify_sheet, iter_eval_rows


def test_classify_sheet():
    assert classify_sheet(["classification", "quantity", "uom"]) == "takeoff"
    assert classify_sheet(["area", "scope", "price"]) == "scope_price"
    assert classify_sheet(["material", "qty", "price"]) == "materials"
    assert classify_sheet(["item", "cost", "markup"]) == "cost_catalog"  # not trainable
    assert classify_sheet(["foo", "bar"]) is None


def test_iter_eval_rows_takeoff(tmp_path):
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Takeoff"
    ws.append(["Classification", "Quantity", "UOM", "Unit Price"])
    ws.append(["Demo existing tile", 120, "SF", 3.5])
    ws.append([None, None, None, None])  # blank -> skipped
    ws.append(["", 5, "EA", 10])  # empty scope -> skipped
    f = tmp_path / "takeoff.xlsx"
    wb.save(f)

    rows = iter_eval_rows(f)
    assert len(rows) == 1
    r = rows[0]
    assert r["sheet_type"] == "takeoff"
    assert r["scope"] == "Demo existing tile"
    assert r["quantity"] == 120.0
    assert r["unit"] == "SF"
    assert r["price"] == 3.5


def test_iter_eval_rows_skips_cost_catalog(tmp_path):
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.append(["Item", "Cost (Low)", "Markup"])
    ws.append(["Dumpster", 610, 70])
    f = tmp_path / "cat.xlsx"
    wb.save(f)
    assert iter_eval_rows(f) == []


def test_iter_eval_rows_requires_an_output_value(tmp_path):
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.append(["Classification", "Quantity", "UOM", "Unit Price"])
    ws.append(["Scope with no numbers", None, "SF", None])  # no qty AND no price -> skip
    f = tmp_path / "t.xlsx"
    wb.save(f)
    assert iter_eval_rows(f) == []


def test_iter_eval_rows_materials_unit_price_not_double_mapped(tmp_path):
    # A combined "Unit Price" column (no UOM column) must resolve to price only,
    # never also to unit (which would emit a corrupt gold label).
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Materials"
    ws.append(["Material", "Qty", "Unit Price"])
    ws.append(["Oak flooring", 200, 3.5])
    f = tmp_path / "mat.xlsx"
    wb.save(f)

    rows = iter_eval_rows(f)
    assert len(rows) == 1
    r = rows[0]
    assert r["sheet_type"] == "materials"
    assert r["scope"] == "Oak flooring"
    assert r["quantity"] == 200.0
    assert r["unit"] is None
    assert r["price"] == 3.5
