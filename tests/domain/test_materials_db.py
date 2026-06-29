import sqlite3
from pathlib import Path

from joist_llm.domain.materials_db import init_materials_db


def test_init_creates_tables_and_rebuilds_materials(tmp_path: Path):
    db = tmp_path / "materials.db"
    init_materials_db(db)
    con = sqlite3.connect(db)
    # seed a materials row and an llm_cache row
    con.execute("INSERT INTO materials(description) VALUES ('x')")
    con.execute("INSERT INTO llm_cache(src_line_item_id, verdict) VALUES (1, 'keep')")
    con.commit()
    con.close()

    init_materials_db(db)  # re-init: materials dropped, llm_cache kept
    con = sqlite3.connect(db)
    assert con.execute("SELECT COUNT(*) FROM materials").fetchone()[0] == 0
    assert con.execute("SELECT COUNT(*) FROM llm_cache").fetchone()[0] == 1


import pytest

from joist_llm.domain.materials_db import classify, build_materials_db
from joist_llm.domain.subbids_db import build_spine, init_db, ingest_extraction


@pytest.mark.parametrize("description,unit,expected", [
    ("Material - Tile", "SF", "keep"),                       # material prefix
    ("Materials - Bravada engineered flooring", "SF", "keep"),
    ("Material & Labor to Paint walls", "LS", "drop"),       # labor token
    ("Materials delivery flat fee", "EA", "drop"),           # delivery + flat fee
    ("Install tile backsplash", "SF", "drop"),               # install token
    ("Calacatta quartz slab", "SLAB", "keep"),               # material unit
    ("White oak flooring", "SF", "keep"),                    # material unit
    ("Kohler undermount sink", "EA", "keep"),                # count unit + product noun
    ("Misc allowance", "LS", "ambiguous"),                   # lump sum, no signal
    ("Touchscreen Summit interior", "EA", "ambiguous"),      # count unit, noun not listed
    ("Once Per Week Service", "EA", "drop"),                 # service token
])
def test_classify(description, unit, expected):
    assert classify(description, unit) == expected


def _src_db_with_items(tmp_path: Path) -> Path:
    proj = tmp_path / "2566R_muglia_6633_n_palm_canyon_dr" / "sub_bids"
    proj.mkdir(parents=True)
    (proj / "tile_acme_1,000.00_01.22.26.pdf").write_bytes(b"%PDF")
    src = tmp_path / "sub-bids.db"
    init_db(src)
    build_spine(tmp_path, src)
    doc_id = "2566R_muglia_6633_n_palm_canyon_dr__tile_acme_1,000.00_01.22.26"
    ingest_extraction(src, doc_id, {"total_amount": 1000.0, "line_items": [
        {"description": "Material - Tile", "quantity": 50, "unit": "SF",
         "unit_price": 5.0, "total": 250.0, "trade": "tile"},        # heuristic keep
        {"description": "Install tile", "quantity": 50, "unit": "SF",
         "unit_price": 4.0, "total": 200.0, "trade": "tile"},        # heuristic drop
        {"description": "Material: laminate sample", "quantity": 1, "unit": "LS",
         "unit_price": 0.0, "total": 0.0, "trade": "cabinets"},      # keep, has_price=0
        {"description": "Misc keepme allowance", "quantity": 1, "unit": "EA",
         "unit_price": 99.0, "total": 99.0, "trade": "tile"},        # ambiguous -> llm keep (EA survives LS guard)
        {"description": "Misc dropme allowance", "quantity": 1, "unit": "LS",
         "unit_price": 12.0, "total": 12.0, "trade": "tile"},        # ambiguous -> llm drop
        {"description": "Rough framing", "quantity": 1, "unit": "LS",
         "unit_price": 500.0, "total": 500.0, "trade": "framing"},   # OUT trade, excluded
    ]})
    return src


def test_build_mines_keepers_with_provenance(tmp_path: Path):
    src = _src_db_with_items(tmp_path)
    dst = tmp_path / "materials.db"
    llm = lambda row: "keep" if "keepme" in row["description"].lower() else "drop"
    build_materials_db(src, dst, llm=llm)

    con = sqlite3.connect(dst)
    con.row_factory = sqlite3.Row
    rows = con.execute("SELECT * FROM materials ORDER BY src_line_item_id").fetchall()
    descs = [r["description"] for r in rows]
    assert "Material - Tile" in descs
    assert "Material: laminate sample" in descs
    assert "Misc keepme allowance" in descs
    assert "Install tile" not in descs           # heuristic drop
    assert "Misc dropme allowance" not in descs  # llm drop
    assert "Rough framing" not in descs          # OUT trade

    tile = next(r for r in rows if r["description"] == "Material - Tile")
    assert tile["vendor"] == "acme"
    assert tile["project_code"] == "2566R"
    assert tile["trade"] == "tile"
    assert tile["has_price"] == 1
    assert tile["classified_by"] == "heuristic"

    sample = next(r for r in rows if r["description"].startswith("Material: laminate"))
    assert sample["has_price"] == 0              # zero price kept, flagged

    keepme = next(r for r in rows if "keepme" in r["description"])
    assert keepme["classified_by"] == "llm"


def test_llm_cache_skips_judged_rows_on_rerun(tmp_path: Path):
    src = _src_db_with_items(tmp_path)
    dst = tmp_path / "materials.db"
    calls = {"n": 0}

    def llm(row):
        calls["n"] += 1
        return "keep" if "keepme" in row["description"].lower() else "drop"

    build_materials_db(src, dst, llm=llm)
    first = calls["n"]
    assert first == 2  # two ambiguous rows (keepme + dropme)

    build_materials_db(src, dst, llm=llm)  # rebuild: cache hits, no new calls
    assert calls["n"] == first


from joist_llm.domain.materials_db import _verdict_from_text


@pytest.mark.parametrize("text,expected", [
    ("KEEP", "keep"),
    ("keep — pure material", "keep"),
    ("DROP", "drop"),
    ("this is bundled labor, DROP", "drop"),
    ("unsure", "drop"),     # default conservative
    ("", "drop"),
])
def test_verdict_from_text(text, expected):
    assert _verdict_from_text(text) == expected


def test_llm_cache_persists_midrun_on_crash(tmp_path: Path):
    # 60 ambiguous rows; llm raises on the 55th call. The periodic commit (every 50)
    # must have persisted the first batch so a rerun resumes from cache instead of
    # redoing the whole ~5k-call LLM pass.
    proj = tmp_path / "2566R_muglia_6633_n_palm_canyon_dr" / "sub_bids"
    proj.mkdir(parents=True)
    (proj / "tile_acme_1,000.00_01.22.26.pdf").write_bytes(b"%PDF")
    src = tmp_path / "sub-bids.db"
    init_db(src)
    build_spine(tmp_path, src)
    doc_id = "2566R_muglia_6633_n_palm_canyon_dr__tile_acme_1,000.00_01.22.26"
    items = [{"description": f"Misc allowance {i}", "quantity": 1, "unit": "LS",
              "unit_price": 1.0, "total": 1.0, "trade": "tile"} for i in range(60)]
    ingest_extraction(src, doc_id, {"total_amount": 1000.0, "line_items": items})
    dst = tmp_path / "materials.db"

    calls = {"n": 0}

    def flaky(row):
        calls["n"] += 1
        if calls["n"] == 55:
            raise RuntimeError("server hiccup")
        return "keep"

    with pytest.raises(RuntimeError):
        build_materials_db(src, dst, llm=flaky)

    con = sqlite3.connect(dst)
    cached = con.execute("SELECT COUNT(*) FROM llm_cache").fetchone()[0]
    con.close()
    assert cached == 50  # one committed batch survived; rows 51-54 rolled back

    # rerun: 50 from cache, 10 uncached -> exactly 10 new llm calls
    calls2 = {"n": 0}

    def counting(row):
        calls2["n"] += 1
        return "keep"

    build_materials_db(src, dst, llm=counting)
    assert calls2["n"] == 10


def test_bare_lumpsum_dropped_but_callout_lumpsum_kept(tmp_path: Path):
    # An LLM 'keep' on a bare room-label lump sum is overridden by the build guard;
    # a lump sum with a real material callout survives.
    proj = tmp_path / "2566R_muglia_6633_n_palm_canyon_dr" / "sub_bids"
    proj.mkdir(parents=True)
    (proj / "cabinets_acme_1,000.00_01.22.26.pdf").write_bytes(b"%PDF")
    src = tmp_path / "sub-bids.db"
    init_db(src)
    build_spine(tmp_path, src)
    doc_id = "2566R_muglia_6633_n_palm_canyon_dr__cabinets_acme_1,000.00_01.22.26"
    ingest_extraction(src, doc_id, {"total_amount": 1000.0, "line_items": [
        {"description": "Kitchen", "quantity": 1, "unit": "LS",
         "unit_price": 5000.0, "total": 5000.0, "trade": "cabinets"},     # bare LS -> dropped
        {"description": "Rift oak veneer cabinets", "quantity": 1, "unit": "LS",
         "unit_price": 8000.0, "total": 8000.0, "trade": "cabinets"},     # callout LS -> kept
    ]})
    dst = tmp_path / "materials.db"
    build_materials_db(src, dst, llm=lambda row: "keep")  # LLM keeps both

    con = sqlite3.connect(dst)
    descs = [r[0] for r in con.execute("SELECT description FROM materials").fetchall()]
    assert "Kitchen" not in descs                      # bare lump sum dropped by guard
    assert "Rift oak veneer cabinets" in descs         # material callout survives
