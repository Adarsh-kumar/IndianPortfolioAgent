import json

import pytest

from indian_portfolio_agent.portfolio.sleeves import SectorView, default_sleeve, load_sector_views


def view(stage, rating="BUY", cap=4.0):
    return SectorView("Defence", stage, rating, "HIGH", cap)


@pytest.mark.parametrize("name,expected", [
    ("NIPPON INDIA ETF NIFTY BEES", "core"),
    ("ICICI PRUDENTIAL NIFTY 50 ETF", "core"),
    ("MOTILAL OSWAL MOMENTUM FUND", "core"),
    ("NIPPON INDIA ETF GOLD BEES", "ballast"),
    ("NIPPON INDIA ETF LIQUID BEES", "ballast"),
    ("SILVER TOUCH TECHNOLOGIES LTD", None),  # a company, not a silver fund
    ("QUALITY POWER ELECTRICAL EQUIPMENTS", None),
])
def test_funds_are_recognised_by_name(name, expected):
    got = default_sleeve(name, "Defence", {})
    if expected is None:
        assert got == "unassigned"
    else:
        assert got == expected


def test_direct_stock_follows_the_sector_view():
    assert default_sleeve("X LTD", "Defence", {"Defence": view(3)}) == "policy"
    assert default_sleeve("X LTD", "Defence", {"Defence": view(2, "STRONG_BUY")}) == "policy"
    assert default_sleeve("X LTD", "Defence", {"Defence": view(1)}) == "option"       # early
    assert default_sleeve("X LTD", "Defence", {"Defence": view(3, "HOLD")}) == "option"
    assert default_sleeve("X LTD", "Defence", {"Defence": view(4, "AVOID")}) == "option"


def test_unanalysed_or_unstaged_sector_stays_unassigned():
    assert default_sleeve("X LTD", "Defence", {}) == "unassigned"
    assert default_sleeve("X LTD", "Defence", {"Defence": view(None)}) == "unassigned"


def write_run(folder, name, dives):
    (folder / name).write_text(json.dumps({"sector_deep_dives": dives}), encoding="utf-8")


def test_loader_takes_latest_run_per_sector(tmp_path):
    write_run(tmp_path, "RUN-20260101000000.json", {
        "Defence": {"rating": "HOLD", "confidence": "LOW", "evidence_stage": 1, "max_position_pct": 0.5},
        "Pharma": {"rating": "BUY", "confidence": "HIGH"},
    })
    write_run(tmp_path, "RUN-20260601000000.json", {
        "Defence": {"rating": "BUY", "confidence": "HIGH", "evidence_stage": 3, "max_position_pct": 4.0},
    })
    views = load_sector_views(tmp_path)
    assert views["Defence"].stage == 3 and views["Defence"].run_id == "RUN-20260601000000"
    assert views["Defence"].max_position_pct == 4.0
    # an older run that predates evidence stages has no stage
    assert views["Pharma"].stage is None and views["Pharma"].rating == "BUY"


def test_loader_skips_bad_files_and_missing_folder(tmp_path):
    (tmp_path / "RUN-1.json").write_text("{not json", encoding="utf-8")
    (tmp_path / "RUN-2.json").write_text("[]", encoding="utf-8")
    (tmp_path / "RUN-3.json").write_text(json.dumps({"sector_deep_dives": "oops"}), encoding="utf-8")
    write_run(tmp_path, "RUN-4.json", {"Defence": "not a dict"})
    assert load_sector_views(tmp_path) == {}
    assert load_sector_views(tmp_path / "missing") == {}


def test_loader_ignores_non_numeric_stage_and_cap(tmp_path):
    write_run(tmp_path, "RUN-1.json", {
        "Defence": {"rating": "BUY", "evidence_stage": True, "max_position_pct": "4"},
    })
    v = load_sector_views(tmp_path)["Defence"]
    assert v.stage is None and v.max_position_pct is None
