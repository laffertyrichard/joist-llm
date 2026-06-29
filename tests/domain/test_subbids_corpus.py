from pathlib import Path

from joist_llm.domain.subbids import iter_subbid_docs, parse_project_folder


def test_parse_project_folder_with_date_prefix():
    p = parse_project_folder("(06.06.26) 2425C_summit_sales_center_5010_n_camelback_ridge_dr")
    assert p["code"] == "2425C"
    assert p["name"] == "summit sales center"
    assert p["address"] == "5010 n camelback ridge dr"


def test_parse_project_folder_no_date_prefix():
    p = parse_project_folder("2566R_muglia_6633_n_palm_canyon_dr")
    assert p["code"] == "2566R"
    assert p["name"] == "muglia"
    assert p["address"] == "6633 n palm canyon dr"


def test_parse_project_folder_no_code():
    p = parse_project_folder("_inventory")
    assert p["code"] is None
    assert p["name"] == "inventory"
    assert p["address"] is None


def test_iter_subbid_docs(tmp_path: Path):
    proj = tmp_path / "2566R_muglia_6633_n_palm_canyon_dr" / "sub_bids"
    proj.mkdir(parents=True)
    (proj / "cabinets_vip_45,814.28_01.22.26.pdf").write_bytes(b"%PDF")
    (proj / "~drywall_si_9,800.00_01.29.26.pdf").write_bytes(b"%PDF")
    (proj / "notes.txt").write_text("skip me")  # non-extractable
    # a non-sub_bids dir must be ignored
    (tmp_path / "2566R_muglia_6633_n_palm_canyon_dr" / "bid_docs").mkdir()

    docs = list(iter_subbid_docs(tmp_path))
    assert len(docs) == 2
    d = next(x for x in docs if not x["filename"].startswith("~"))
    assert d["folder_name"] == "2566R_muglia_6633_n_palm_canyon_dr"
    assert d["doc_id"] == "2566R_muglia_6633_n_palm_canyon_dr__cabinets_vip_45,814.28_01.22.26"
    assert d["file_format"] == "pdf"
