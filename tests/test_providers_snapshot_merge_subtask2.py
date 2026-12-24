from __future__ import annotations

import json

from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from indian_portfolio_agent.api import schemas
from indian_portfolio_agent.db.models import Base, CompanyMetric, CompanyQualitative, ResearchCache
from indian_portfolio_agent.portfolio.diagnostic_service import diagnose_portfolio
from indian_portfolio_agent.portfolio.snapshot_store import build_bundle_from_local_state
from indian_portfolio_agent.retrieve.providers import resolve_company_scorecards


def test_providers_enriches_indexed_company_with_qualitative_verification():
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    Base.metadata.create_all(engine)
    maker = sessionmaker(engine, expire_on_commit=False)

    called_with = []

    def _fake_web_fn(isin: str, name: str, sector: str, macro_brief: str) -> dict:
        called_with.append(isin)
        return {
            "isin": isin,
            "name": name,
            "sector": sector,
            "rev_growth_yoy_pct": 99.0,  # stale web number: audited CompanyMetric must win
            "qualification_score": 3,
            "qualification_evidence": "Rolls-Royce & MoD multi-year qualification certified.",
            "repeatability_score": 3,
            "repeatability_evidence": "Repeat engine/radar sub-assembly LTSAs.",
            "policy_promise_checks": [
                {"claim_or_theme": "Defence indigenisation", "status": "confirmed", "evidence": "FY27 order book 3.4x sales"}
            ],
            "web_citations": [{"url": "https://example.com/bel", "title": "Q2 Call"}],
            "summary": "Confirmed order-book conversion.",
        }

    with maker() as s:
        s.add(CompanyMetric(
            isin="INE263A01024",
            name="BHARAT ELECTRONICS LTD",
            source="yfinance_pilot",
            as_of_date="2026-12-21",
            metrics_json=json.dumps({
                "rev_growth_yoy_pct": 18.0,
                "ebitda_growth_yoy_pct": 21.0,
                "roce_pct": 26.0,
                "cfo_inr_cr": 2100.0,
                "ebitda_inr_cr": 3000.0,
                "fcf_inr_cr": 1200.0,
                "fwd_ev_ebitda": 24.0,
            }),
        ))
        s.commit()

        res = resolve_company_scorecards(
            s,
            [("INE263A01024", "BHARAT ELECTRONICS LTD", "Defence")],
            allow_web=True,
            web_fn=_fake_web_fn,
        )
        assert called_with == ["INE263A01024"]
        sc = res["INE263A01024"]
        assert sc["data_mix"] == "mixed"
        assert sc["enrichment_tier"] == "cited_top250"
        assert sc["financial_ratios"]["rev_growth_yoy_pct"] == 18.0
        assert sc["dimensions"]["qualification"]["score"] == 3
        assert len(sc["policy_promise_checks"]) == 1

        qual_row = s.scalar(select(CompanyQualitative).where(CompanyQualitative.isin == "INE263A01024"))
        assert qual_row is not None
        assert qual_row.qualification_score == 3

        # Subsequent call with allow_web=False merges persisted CompanyMetric + CompanyQualitative cleanly
        offline = resolve_company_scorecards(
            s,
            [("INE263A01024", "BHARAT ELECTRONICS LTD", "Defence")],
            allow_web=False,
        )
        assert offline["INE263A01024"]["data_mix"] == "mixed"
        assert offline["INE263A01024"]["dimensions"]["repeatability"]["score"] == 3


def test_snapshot_store_merges_metric_and_research_cache_into_diagnose(tmp_path):
    (tmp_path / "security_master.csv").write_text(
        "isin,symbol,name,canonical_sector,sub_sector,value_chain_role,archetype\n"
        "INE769A01020,AARTIIND,AARTI INDUSTRIES LTD,Manufacturing,specialty_chemicals,upstream_producer,complex_mfg_pharma\n",
        encoding="utf-8",
    )
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    Base.metadata.create_all(engine)

    with sessionmaker(engine, expire_on_commit=False)() as s:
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
        # Legacy ResearchCache entry for an ISIN that ALREADY has CompanyMetric: must merge, not skip!
        s.add(ResearchCache(
            cache_key="company:INE769A01020",
            kind="company",
            provenance="web",
            payload_json=json.dumps({
                "isin": "INE769A01020",
                "qualification_score": 3,
                "qualification_evidence": "Zone-4 & MPP complex chemistries verified.",
                "repeatability_score": 3,
                "repeatability_evidence": "15-year integration LTSA signed.",
                "policy_promise_checks": [
                    {"claim_or_theme": "Zone-4 capex", "status": "confirmed", "evidence": "FY27 commissioning active"}
                ],
                "summary": "Deep process chemistry moat with trough margins.",
            }),
        ))
        s.commit()

        bundle = build_bundle_from_local_state(s, data_dir=tmp_path, outputs_dir=tmp_path / "out")

    sc = bundle.company_scorecards["INE769A01020"]
    assert sc["data_mix"] == "mixed"
    assert sc["enrichment_tier"] == "cited_top250"
    assert sc["dimensions"]["qualification"]["score"] == 3
    assert sc["financial_ratios"]["roce_pct"] == 9.5

    diag = diagnose_portfolio(
        bundle,
        schemas.DiagnoseRequest(holdings=[{
            "isin": "INE769A01020",
            "name": "AARTI INDUSTRIES LTD",
            "buy_value": 177438.03,
            "current_value": 159048.45,
        }]),
    )
    ev = diag.holdings[0].evidence_summary
    assert ev["data_mix"] == "mixed"
    assert ev["enrichment_tier"] == "cited_top250"
    assert len(ev["policy_promise_checks"]) == 1
