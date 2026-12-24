from __future__ import annotations

import json

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from indian_portfolio_agent.db.models import Base, CompanyMetric, CompanyQualitative, Holding, Security, Snapshot
from indian_portfolio_agent.portfolio.pms_service import get_growth_alignment


def test_pms_get_growth_alignment_uses_calibrated_engine_and_merges_qual(tmp_path):
    # Deliberately place an inflated stale RUN-20261209 file in outputs_dir to verify it is ignored
    out_dir = tmp_path / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "RUN-20261209120000.json").write_text(json.dumps({
        "sector_deep_dives": {
            "Capital Markets": {"stage": 4, "rating": "STRONG_BUY", "net_macro_score": 82.0}
        }
    }), encoding="utf-8")

    # Local policy claim creating headwind on Capital Markets
    (tmp_path / "policy_claims.yaml").write_text(
        "- claim_id: sebi-curb-test\n"
        "  sector: Capital Markets\n"
        "  sub_theme: fno_sizing\n"
        "  value_chain_role: all\n"
        "  mechanism: regulatory_price_control\n"
        "  commitment_stage: 4\n"
        "  direction: headwind\n"
        "  magnitude_note: SEBI tightened index derivative sizing.\n"
        "  affected_clusters: [regulatory_sensitive]\n"
        "  time_horizon: cyclical_6_18m\n"
        "  published_date: '2026-10-15'\n"
        "  source_type: sebi\n"
        "  exact_quote: Tighter index derivative sizing.\n",
        encoding="utf-8",
    )

    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    Base.metadata.create_all(engine)
    with sessionmaker(engine, expire_on_commit=False)() as s:
        s.add(Security(isin="INE118H01025", name="BSE LIMITED", canonical_sector="Capital Markets"))
        snap = Snapshot(user_id="local", file_sha256="abc123")
        s.add(snap)
        s.flush()
        s.add(Holding(
            snapshot_id=snap.id, user_id="local", isin="INE118H01025", name="BSE LIMITED",
            quantity=100, avg_buy_price=2000, buy_value=200000, closing_price=2500, closing_value=250000, unrealised_pnl=50000,
        ))
        s.add(CompanyMetric(
            isin="INE118H01025", name="BSE LIMITED", source="yfinance_pilot", as_of_date="2026-12-21",
            metrics_json=json.dumps({
                "rev_growth_yoy_pct": 35.0, "ebitda_growth_yoy_pct": 40.0,
                "roce_pct": 30.0, "roe_pct": 25.0, "pe_ratio": 40.0,
            }),
        ))
        s.add(CompanyQualitative(
            isin="INE118H01025", name="BSE LIMITED", sector="Capital Markets",
            qualification_score=3, qualification_evidence="Exchange monopoly license.",
            repeatability_score=3, repeatability_evidence="Recurring transaction & listing fees.",
            summary="Structural exchange moat facing cyclical SEBI F&O moderation.",
        ))
        s.commit()

        out = get_growth_alignment(s, "local", out_dir, data_dir=tmp_path)
        assert out is not None
        assert out.sector_views["Capital Markets"]["rating"] == "HOLD"
        assert out.company_scorecards["INE118H01025"]["data_mix"] == "mixed"
        assert out.company_scorecards["INE118H01025"]["dimensions"]["qualification"]["score"] == 3
