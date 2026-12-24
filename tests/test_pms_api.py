import json

import pytest
from fastapi.testclient import TestClient
from portfolio_fixtures import make_statement
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from indian_portfolio_agent.api import app as app_module
from indian_portfolio_agent.db.models import Base
from indian_portfolio_agent.db.session import get_session
from indian_portfolio_agent.portfolio import sectors as sectors_module

SECTORS = ["Defence", "Capital Markets", "Pharmaceuticals", "Banking & Finance"]
GUESS = {"INE263A01024": "Defence", "INE118H01025": "Capital Markets", "INE338H01029": "Pharmaceuticals"}


@pytest.fixture
def client(monkeypatch, tmp_path):
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    Base.metadata.create_all(engine)
    maker = sessionmaker(engine, expire_on_commit=False)

    def override():
        with maker() as s:
            yield s

    def fake_chat(messages, model):
        isins = [line.split(" | ")[0] for line in messages[1]["content"].split("Companies:\n")[1].splitlines()]
        return json.dumps({i: GUESS.get(i, "Not A Sector") for i in isins})

    monkeypatch.setattr(sectors_module, "all_canonical_sectors", lambda: SECTORS)
    monkeypatch.setattr(app_module, "all_canonical_sectors", lambda: SECTORS)
    real = sectors_module.ensure_securities
    monkeypatch.setattr(app_module, "ensure_securities", lambda s, c: real(s, c, chat=fake_chat))
    app_module.app.dependency_overrides[get_session] = override
    app_module.app.dependency_overrides[app_module.outputs_dir] = lambda: tmp_path
    c = TestClient(app_module.app)
    c.reports = tmp_path
    yield c
    app_module.app.dependency_overrides.clear()


def test_profile_and_watchlist_roundtrip(client):
    r = client.get("/api/profile").json()
    assert r["risk_band"] == "medium" and r["min_analysis_inr"] == 50_000.0

    put = client.put("/api/profile", json={
        "risk_band": "high",
        "external_values": {"ballast": 250_000, "core": 100_000},
        "min_analysis_inr": 20_000,
        "target_max_active_holdings": 25,
    })
    assert put.status_code == 200
    assert client.get("/api/profile").json()["risk_band"] == "high"

    w = client.post("/api/watchlist", json={
        "isin": "INE794A01010",
        "name": "NEULAND LABS",
        "sector": "Pharmaceuticals",
        "target_sleeve": "compounders",
        "note": "Peptide CDMO GARP",
    })
    assert w.status_code == 200
    assert len(client.get("/api/watchlist").json()) == 1
    assert client.delete("/api/watchlist/INE794A01010").status_code == 200
    assert client.get("/api/watchlist").json() == []


def test_grounding_imports_and_unified_alignment(client):
    (client.reports / "RUN-20261210000000.json").write_text(json.dumps({
        "sector_deep_dives": {
            "Defence": {"rating": "BUY", "confidence": "HIGH", "evidence_stage": 4, "max_position_pct": 6.0, "axis_regime": "TAILWIND", "net_macro_score": 70.0},
            "Pharmaceuticals": {"rating": "BUY", "confidence": "HIGH", "evidence_stage": 4, "max_position_pct": 6.0, "axis_regime": "TAILWIND", "net_macro_score": 52.5},
            "Capital Markets": {"rating": "HOLD", "confidence": "HIGH", "evidence_stage": 4, "max_position_pct": 3.0, "axis_regime": "TAILWIND", "net_macro_score": 32.5},
        }
    }), encoding="utf-8")

    # Upload statement: BEL 38k, BSE 15k, Concord 25k
    assert client.post("/api/holdings/upload", files={"file": ("h.xlsx", make_statement())}).status_code == 200
    client.put("/api/profile", json={
        "risk_band": "medium",
        "external_values": {"ballast": 100_000},
        "min_analysis_inr": 20_000,  # BSE (15k) becomes tracking; BEL (38k) & Concord (25k) stay active
        "target_max_active_holdings": 30,
    })

    # Upload grounded company financials CSV
    co_csv = (
        "isin,name,rev_growth_yoy_pct,ebitda_growth_yoy_pct,roce_pct,cfo_inr_cr,ebitda_inr_cr,fcf_inr_cr,wc_days,fwd_ev_ebitda,qualification_score,repeatability_score,macro_clusters\n"
        "INE263A01024,BHARAT ELECTRONICS LTD,22,26,28,4500,5200,3200,95,28,3,3,govt_capex\n"
        "INE338H01029,CONCORD BIOTECH,-12,-10,18,180,367,40,165,30,2,2,china_supply\n"
        "INE794A01010,NEULAND LABS,37,76,22.5,420,603,150,110,24,3,3,us_export|china_supply\n"
    ).encode()
    res_co = client.post("/api/grounding/company-metrics", files={"file": ("co.csv", co_csv)})
    assert res_co.status_code == 200 and res_co.json()["imported_count"] == 3

    # Upload grounded macro indicators CSV
    macro_csv = (
        "series_id,market,obs_date,value,unit,source\n"
        "us_10y_yield_pct,US,2026-12-10,4.15,%,FRED\n"
        "in_10y_yield_pct,IN,2026-12-10,6.75,%,FBIL\n"
        "china_ppi_yoy_pct,CHINA,2026-12-10,-2.1,%,NBS\n"
    ).encode()
    res_mac = client.post("/api/grounding/macro-indicators", files={"file": ("macro.csv", macro_csv)})
    assert res_mac.status_code == 200 and res_mac.json()["imported_count"] == 3

    client.post("/api/watchlist", json={
        "isin": "INE794A01010", "name": "NEULAND LABS",
        "sector": "Pharmaceuticals", "target_sleeve": "compounders",
    })

    # Fast alignment endpoint (no LLM calls)
    align = client.get("/api/portfolio/alignment")
    assert align.status_code == 200
    body = align.json()
    assert body["macro"]["in_us_10y_spread_bps"] == 260.0
    assert body["macro"]["china_supply_commodity"] == "DUMPING_HEADWIND"
    assert body["alignment"]["tracking_holdings"] == ["BSE LIMITED"]
    assert body["company_scorecards"]["INE263A01024"]["company_stage"] == 4
    assert "value_trap_risk" in body["company_scorecards"]["INE338H01029"]["broken_link_flags"]
    assert any(d["isin"] == "INE794A01010" for d in body["alignment"]["deployment_ideas"])

    # Unified analyse-portfolio endpoint (allow_web=False uses indexed/cached cleanly & saves artifact)
    run_res = client.post("/api/analyse-portfolio", json={
        "allow_web": False, "run_sector_analysis": False, "run_company_analysis": False,
    })
    assert run_res.status_code == 200
    out = run_res.json()
    assert out["run_id"].startswith("PORTFOLIO-RUN-")
    assert (client.reports / f"{out['run_id']}.json").exists()
