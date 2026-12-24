import json

import pytest
from fastapi.testclient import TestClient
from portfolio_fixtures import ROWS, make_statement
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
def client(monkeypatch):
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    Base.metadata.create_all(engine)
    maker = sessionmaker(engine, expire_on_commit=False)

    def override():
        with maker() as s:
            yield s

    calls = []

    def fake_chat(messages, model):
        calls.append(messages)
        isins = [line.split(" | ")[0] for line in messages[1]["content"].split("Companies:\n")[1].splitlines()]
        return json.dumps({i: GUESS.get(i, "Not A Sector") for i in isins})

    monkeypatch.setattr(sectors_module, "all_canonical_sectors", lambda: SECTORS)
    monkeypatch.setattr(app_module, "all_canonical_sectors", lambda: SECTORS)
    real = sectors_module.ensure_securities
    monkeypatch.setattr(app_module, "ensure_securities", lambda s, c: real(s, c, chat=fake_chat))
    app_module.app.dependency_overrides[get_session] = override
    c = TestClient(app_module.app)
    c.chat_calls = calls
    yield c
    app_module.app.dependency_overrides.clear()


def upload(client, data=None, name="holdings.xlsx"):
    return client.post("/api/holdings/upload", files={"file": (name, data or make_statement())})


def test_empty_state_returns_null(client):
    assert client.get("/api/portfolio").json() is None


def test_upload_then_portfolio_view(client):
    r = upload(client)
    assert r.status_code == 200
    body = r.json()
    assert body["duplicate"] is False and body["snapshot"]["holdings_count"] == 3
    assert body["snapshot"]["as_of_date"] == "2025-11-28"

    p = client.get("/api/portfolio").json()
    t = p["totals"]
    assert t["invested"] == 40000 + 10000 + 35000
    assert t["current_value"] == 38000 + 15000 + 25000
    assert t["unrealised_pnl"] == -2000 + 5000 - 10000 and t["losers_count"] == 2
    # largest position first; weights sum to ~100
    assert [h["isin"] for h in p["holdings"]][0] == "INE263A01024"
    assert sum(h["weight_pct"] for h in p["holdings"]) == pytest.approx(100, abs=0.05)
    concord = next(h for h in p["holdings"] if h["isin"] == "INE338H01029")
    assert concord["pnl_pct"] == pytest.approx(-28.57, abs=0.01) and concord["sector"] == "Pharmaceuticals"
    assert {s["sector"] for s in p["sectors"]} == {"Defence", "Capital Markets", "Pharmaceuticals"}


def test_same_file_twice_is_a_duplicate_not_a_second_snapshot(client):
    upload(client)
    assert upload(client).json()["duplicate"] is True
    assert len(client.get("/api/snapshots").json()) == 1


def test_invalid_sector_from_model_becomes_unmapped_and_is_reported(client):
    rows = [*ROWS, ("MYSTERY LTD", "INE000A01010", 1, 10.0, 10.0)]
    body = upload(client, make_statement(rows=rows)).json()
    assert body["unmapped_isins"] == ["INE000A01010"]


def test_classifier_is_called_once_per_new_security(client):
    upload(client)
    n = len(client.chat_calls)
    upload(client, make_statement(rows=ROWS[:2]))  # different file, same securities
    assert len(client.chat_calls) == n


def test_classifier_failure_does_not_fail_upload(client, monkeypatch):
    def boom(messages, model):
        raise RuntimeError("no api key")
    real = sectors_module.ensure_securities
    monkeypatch.setattr(app_module, "ensure_securities", lambda s, c: real(s, c, chat=boom))
    r = upload(client)
    assert r.status_code == 200 and len(r.json()["unmapped_isins"]) == 3


def test_manual_sector_override_sticks_across_reupload(client):
    upload(client)
    r = client.put("/api/securities/INE338H01029/sector", json={"sector": "Healthcare"})
    assert r.status_code == 422  # not in this test's sector list
    assert client.put("/api/securities/INE338H01029/sector", json={"sector": "Banking & Finance"}).status_code == 200
    # A different file that still contains the security: its override must survive.
    upload(client, make_statement(rows=[ROWS[2], (*ROWS[1][:3], 1000.0, 1400.0)]))
    p = client.get("/api/portfolio").json()
    h = next(h for h in p["holdings"] if h["isin"] == "INE338H01029")
    assert h["sector"] == "Banking & Finance" and h["sector_source"] == "manual"


def test_notes_persist_across_snapshots_and_empty_note_clears(client):
    upload(client)
    isin = "INE338H01029"
    assert client.put(f"/api/holdings/{isin}/note", json={"note": "Thesis: CDMO ramp"}).status_code == 200
    upload(client, make_statement(rows=[(*ROWS[2][:3], 700.0, 450.0)]))  # new snapshot
    h = client.get("/api/portfolio").json()["holdings"][0]
    assert h["isin"] == isin and h["note"] == "Thesis: CDMO ramp"
    client.put(f"/api/holdings/{isin}/note", json={"note": "   "})
    assert client.get("/api/portfolio").json()["holdings"][0]["note"] == ""


def test_note_on_unknown_holding_is_404(client):
    upload(client)
    assert client.put("/api/holdings/INE999Z01099/note", json={"note": "x"}).status_code == 404


def test_snapshot_selection_and_latest_by_statement_date(client):
    upload(client)  # as on 2025-11-28
    upload(client, make_statement(rows=[(*ROWS[0][:3], 410.0, 395.0)]))  # different bytes: not a dup
    snaps = client.get("/api/snapshots").json()
    assert len(snaps) == 2
    first = snaps[-1]["id"]
    assert client.get(f"/api/portfolio?snapshot_id={first}").json()["snapshot"]["id"] == first
    assert client.get("/api/portfolio?snapshot_id=999").status_code == 404


@pytest.mark.parametrize("data,status", [(b"hello", 422), (b"PK\x03\x04junk", 422)])
def test_rejects_bad_uploads(client, data, status):
    assert upload(client, data).status_code == status


def test_rejects_oversized_upload(client, monkeypatch):
    monkeypatch.setattr(app_module, "MAX_UPLOAD_BYTES", 100)
    assert upload(client, make_statement()).status_code == 413


def test_ensure_securities_uses_security_master_before_llm(client):
    from pathlib import Path
    from indian_portfolio_agent.config.settings import get_settings

    master = Path(get_settings().data_dir) / "security_master.csv"
    master.write_text(
        "isin,name,canonical_sector,archetype\n"
        "INE263A01024,BHARAT ELECTRONICS LTD,Defence,infra_epc_psu\n"
        "INE118H01025,BSE LIMITED,Capital Markets,financial_nbcf_markets\n",
        encoding="utf-8",
    )
    r = upload(client)
    assert r.status_code == 200
    # LLM should only be asked for the 1 ISIN not in security_master.csv (INE338H01029)
    assert len(client.chat_calls) == 1
    user_msg = client.chat_calls[0][1]["content"]
    assert "INE338H01029" in user_msg
    assert "INE263A01024" not in user_msg
    assert "INE118H01025" not in user_msg

    p = client.get("/api/portfolio").json()
    by_isin = {h["isin"]: h for h in p["holdings"]}
    assert by_isin["INE263A01024"]["sector_source"] == "master"
    assert by_isin["INE118H01025"]["sector_source"] == "master"
    assert by_isin["INE338H01029"]["sector_source"] == "llm"
