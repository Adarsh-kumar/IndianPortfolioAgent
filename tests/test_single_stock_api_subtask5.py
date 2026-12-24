from __future__ import annotations

import json

from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from indian_portfolio_agent.api.app import app, data_dir, get_snapshot_store, outputs_dir
from indian_portfolio_agent.db.models import Base, CompanyMetric
from indian_portfolio_agent.db.session import get_session
from indian_portfolio_agent.portfolio import stock_service
from indian_portfolio_agent.portfolio.snapshot_store import SnapshotStore, build_bundle_from_local_state


def test_single_stock_get_and_verify_endpoints(tmp_path, monkeypatch):
    (tmp_path / "security_master.csv").write_text(
        "isin,symbol,name,canonical_sector,sub_sector,value_chain_role,archetype\n"
        "INE769A01020,AARTIIND,AARTI INDUSTRIES LTD,Manufacturing,specialty_chemicals,upstream_producer,complex_mfg_pharma\n",
        encoding="utf-8",
    )
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    Base.metadata.create_all(engine)
    maker = sessionmaker(engine, expire_on_commit=False)

    with maker() as s:
        s.add(CompanyMetric(
            isin="INE769A01020",
            name="AARTI INDUSTRIES LTD",
            source="yfinance_pilot",
            as_of_date="2026-12-21",
            metrics_json=json.dumps({
                "rev_growth_yoy_pct": 12.0,
                "ebitda_growth_yoy_pct": 15.0,
                "roce_pct": 9.5,
                "cfo_inr_cr": 900.0,
                "ebitda_inr_cr": 1172.0,
                "fcf_inr_cr": 150.0,
                "pe_ratio": 32.0,
            }),
        ))
        s.commit()
        initial_bundle = build_bundle_from_local_state(s, data_dir=tmp_path, outputs_dir=tmp_path / "out")

    store = SnapshotStore(bundle=initial_bundle)

    def _override_session():
        with maker() as s:
            yield s

    app.dependency_overrides[get_session] = _override_session
    app.dependency_overrides[get_snapshot_store] = lambda: store
    app.dependency_overrides[data_dir] = lambda: tmp_path
    app.dependency_overrides[outputs_dir] = lambda: tmp_path / "out"

    orig_verify = stock_service.verify_single_stock

    def _patched_verify(session, query, *, data_dir, outputs_dir, force_refresh=True, web_fn=None):
        def _fake_web(isin, name, sector, brief):
            return {
                "isin": isin,
                "name": name,
                "sector": sector,
                "qualification_score": 3,
                "qualification_evidence": "Zone-4 commissioned.",
                "repeatability_score": 3,
                "repeatability_evidence": "15-year LTSA signed.",
                "policy_promise_checks": [
                    {"claim_or_theme": "Zone-4 commercialisation", "status": "confirmed", "evidence": "Active in FY27"}
                ],
                "summary": "Verified via API.",
            }
        return orig_verify(session, query, data_dir=data_dir, outputs_dir=outputs_dir, force_refresh=force_refresh, web_fn=_fake_web)

    monkeypatch.setattr(stock_service, "verify_single_stock", _patched_verify)

    try:
        client = TestClient(app)
        # 1. Unknown -> 404
        assert client.get("/v1/stock/UNKNOWN999").status_code == 404

        # 2. Stateless read by symbol starts financial_only
        r1 = client.get("/v1/stock/AARTIIND")
        assert r1.status_code == 200
        d1 = r1.json()
        assert d1["isin"] == "INE769A01020"
        assert d1["data_mix"] == "indexed"
        assert d1["enrichment_tier"] == "financial_only"

        # 3. Verify updates CompanyQualitative + SnapshotStore -> mixed & cited_top250
        r2 = client.post("/v1/stock/AARTIIND/verify", json={"force_refresh": True})
        assert r2.status_code == 200
        d2 = r2.json()
        assert d2["data_mix"] == "mixed"
        assert d2["enrichment_tier"] == "cited_top250"
        assert d2["dimensions"]["qualification"]["score"] == 3
        assert len(d2["policy_promise_checks"]) == 1

        # 4. Subsequent GET /v1/stock/AARTIIND reads updated SnapshotStore directly
        r3 = client.get("/v1/stock/AARTIIND")
        assert r3.status_code == 200
        assert r3.json()["data_mix"] == "mixed"
    finally:
        app.dependency_overrides.clear()
