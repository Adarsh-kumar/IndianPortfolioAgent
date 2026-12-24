from __future__ import annotations

import json

from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from indian_portfolio_agent.db.models import Base, CompanyQualitative
from indian_portfolio_agent.portfolio.grounding import merge_company_quant_and_qual


def test_company_qualitative_table_round_trip():
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    Base.metadata.create_all(engine)
    with sessionmaker(engine, expire_on_commit=False)() as s:
        s.add(CompanyQualitative(
            isin="INE769A01020",
            name="AARTI INDUSTRIES LTD",
            sector="Manufacturing",
            sub_sector="specialty_chemicals",
            value_chain_role="upstream_producer",
            qualification_score=3,
            qualification_evidence="Long-term 15-year integration contract & MPP/Zone-4 approvals.",
            repeatability_score=2,
            repeatability_evidence="Multi-year global agrochemical contract.",
            policy_promise_checks_json=json.dumps([
                {"claim_or_theme": "Zone-4 ramp", "status": "confirmed", "evidence": "Zone-4 commissioned FY27"}
            ]),
            summary="Cost base tightened while Zone-4 scales.",
            verified_at="2026-12-21",
        ))
        s.commit()

        fetched = s.scalar(select(CompanyQualitative).where(CompanyQualitative.isin == "INE769A01020"))
        assert fetched is not None
        assert fetched.qualification_score == 3
        assert len(json.loads(fetched.policy_promise_checks_json)) == 1


def test_merge_company_quant_and_qual_never_short_circuits():
    quant_row = {
        "isin": "INE769A01020",
        "name": "AARTI INDUSTRIES LTD",
        "sector": "Manufacturing",
        "as_of_date": "2026-12-21",
        "rev_growth_yoy_pct": 12.0,
        "ebitda_growth_yoy_pct": 15.0,
        "roce_pct": 9.5,  # Note: <12%, so financial-only would assign Q=1!
        "cfo_inr_cr": 900.0,
        "ebitda_inr_cr": 1172.0,
        "fcf_inr_cr": 150.0,
        "fwd_ev_ebitda": 18.0,
    }
    qual_payload = {
        "qualification_score": 3,
        "qualification_evidence": "Zone-4 & MPP complex chemistries qualified by global buyers.",
        "repeatability_score": 3,
        "repeatability_evidence": "4-year $150M + 15-year integration LTSAs.",
        "policy_promise_checks": [
            {"claim_or_theme": "China+1 specialty integration", "status": "confirmed", "evidence": "Two multi-year global contracts signed."}
        ],
        "web_citations": [{"url": "https://example.com/aarti", "title": "Q4 FY26 Call"}],
        "summary": "Verified capability transition alongside cyclical trough margins.",
        "verified_at": "2026-12-21",
        "raw_metrics": {"roce_pct": 25.0},  # Stale web number: audited quant_row (9.5%) MUST win!
    }

    merged = merge_company_quant_and_qual(quant_row, qual_payload)
    assert merged["data_mix"] == "mixed"
    assert merged["enrichment_tier"] == "cited_top250"
    assert merged["financial_ratios"]["roce_pct"] == 9.5
    assert merged["dimensions"]["qualification"]["score"] == 3
    assert "Zone-4" in merged["dimensions"]["qualification"]["evidence"]
    assert merged["dimensions"]["repeatability"]["score"] == 3
    assert len(merged["policy_promise_checks"]) == 1
    assert merged["qualitative_verified_at"] == "2026-12-21"

    # Without qualitative verification, clean fallback to financial_only
    quant_only = merge_company_quant_and_qual(quant_row, None)
    assert quant_only["data_mix"] == "indexed"
    assert quant_only["enrichment_tier"] == "financial_only"
    assert quant_only["dimensions"]["qualification"]["score"] == 1
