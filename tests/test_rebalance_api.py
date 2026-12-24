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
from indian_portfolio_agent.portfolio import allocation
from indian_portfolio_agent.portfolio import sectors as sectors_module
from indian_portfolio_agent.store.sector_map import UNMAPPED_SECTOR

SECTORS = ["Defence", "Capital Markets", "Pharmaceuticals", "Banking & Finance"]
GUESS = {"INE263A01024": "Defence", "INE118H01025": "Capital Markets", "INE338H01029": "Pharmaceuticals"}
BEL, BSE, CONCORD = "INE263A01024", "INE118H01025", "INE338H01029"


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


def write_analysis(folder):
    (folder / "RUN-20260601000000.json").write_text(json.dumps({"sector_deep_dives": {
        "Defence": {"rating": "BUY", "confidence": "HIGH", "evidence_stage": 3, "max_position_pct": 4.0},
        "Pharmaceuticals": {"rating": "BUY", "confidence": "HIGH", "evidence_stage": 1, "max_position_pct": 1.0},
    }}), encoding="utf-8")


def upload(client):
    return client.post("/api/holdings/upload", files={"file": ("h.xlsx", make_statement())})


def rebalance(client, **body):
    return client.post("/api/rebalance", json={"risk_band": "medium", **body})


def test_unmapped_label_matches_the_sector_map():
    assert allocation.UNMAPPED_SECTOR == UNMAPPED_SECTOR


def test_null_before_any_upload(client):
    r = rebalance(client)
    assert r.status_code == 200 and r.json() is None


def test_rebalance_end_to_end(client):
    write_analysis(client.reports)
    upload(client)  # BEL 38,000 (Defence) + BSE 15,000 (Capital Markets) + Concord 25,000 (Pharma)
    out = rebalance(client, external_values={"ballast": 22_000}).json()
    assert out["total_value"] == 100_000

    sleeves = {s["sleeve"]: s for s in out["sleeves"]}
    assert sleeves["policy"]["actual_pct"] == 38.0 and sleeves["policy"]["action"] == "trim"
    assert sleeves["option"]["actual_pct"] == 25.0 and sleeves["option"]["action"] == "trim"
    assert sleeves["core"]["gap_value"] == 47_000 and sleeves["core"]["action"] == "add"
    assert sleeves["ballast"]["action"] == "hold"
    assert sleeves["unassigned"]["value"] == 15_000  # Capital Markets has no analysis

    by_isin = {p["isin"]: p for p in out["positions"]}
    assert by_isin[BEL]["sleeve"] == "policy" and by_isin[CONCORD]["sleeve"] == "option"
    assert by_isin[BSE]["sleeve"] == "unassigned"

    flags = {f["isin"]: f for f in out["position_flags"]}
    assert flags[BEL]["cap_pct"] == 4.0 and flags[BEL]["suggested_trim_value"] == 12_666.67
    assert flags[CONCORD]["cap_pct"] == 2.0 and flags[CONCORD]["suggested_trim_value"] == 8_333.33
    assert flags[BSE]["cap_pct"] == 8.0 and flags[BSE]["suggested_trim_value"] == 5_000


def test_manual_sleeve_wins_and_auto_restores_the_derived_one(client):
    write_analysis(client.reports)
    upload(client)
    assert client.put(f"/api/holdings/{BSE}/sleeve", json={"sleeve": "core"}).status_code == 200
    p = next(p for p in rebalance(client).json()["positions"] if p["isin"] == BSE)
    assert (p["sleeve"], p["sleeve_source"]) == ("core", "manual")

    client.put(f"/api/holdings/{BSE}/sleeve", json={"sleeve": "auto"})
    p = next(p for p in rebalance(client).json()["positions"] if p["isin"] == BSE)
    assert (p["sleeve"], p["sleeve_source"]) == ("unassigned", "derived")


def test_sleeve_endpoint_rejects_unknown_holdings_and_values(client):
    upload(client)
    assert client.put("/api/holdings/INE000000000/sleeve", json={"sleeve": "core"}).status_code == 404
    assert client.put(f"/api/holdings/{BSE}/sleeve", json={"sleeve": "growth"}).status_code == 422


def test_bad_rebalance_input_is_a_422(client):
    upload(client)
    assert rebalance(client, external_values={"gold": 5}).status_code == 422
    assert rebalance(client, external_values={"ballast": -5}).status_code == 422
    assert client.post("/api/rebalance", json={"risk_band": "extreme"}).status_code == 422


def test_unknown_snapshot_is_a_404(client):
    upload(client)
    assert client.post("/api/rebalance?snapshot_id=999", json={}).status_code == 404
