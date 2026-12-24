from __future__ import annotations

import json

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from indian_portfolio_agent.analysis.company_scorecard import apply_company_scorecard
from indian_portfolio_agent.analysis.macro_regime import (
    GlobalMacroSnapshot,
    assess_macro_regime,
)
from indian_portfolio_agent.api import schemas
from indian_portfolio_agent.cli.publish_snapshot import run_publish_pipeline
from indian_portfolio_agent.db.models import Base
from indian_portfolio_agent.portfolio.diagnostic_service import diagnose_portfolio
from indian_portfolio_agent.portfolio.snapshot_publisher import (
    SnapshotGateError,
    diff_snapshot_bundles,
    publish_snapshot_bundle,
)
from indian_portfolio_agent.portfolio.snapshot_store import (
    DiagnosticSnapshotBundle,
    load_bundle_from_file,
    scorecards_to_company_views,
)
from indian_portfolio_agent.retrieve.macro_sync import MacroFreshnessReport


def _bundle(version: str, cards: dict, master: dict) -> DiagnosticSnapshotBundle:
    snap = GlobalMacroSnapshot(as_of_date="2026-12-20")
    assess = assess_macro_regime(snap)
    return DiagnosticSnapshotBundle(
        snapshot_version=version,
        ruleset_version="0.1.0",
        macro_snapshot=snap,
        macro_assessment=assess,
        security_master=master,
        sector_views={},
        company_scorecards=cards,
        company_views=scorecards_to_company_views(cards),
    )


def _card(isin: str, name: str, stage_scores: tuple[int, int, int, int, int, int], as_of: str, tier: str) -> dict:
    e, c, q, r, g, ro = stage_scores
    out = apply_company_scorecard({
        "isin": isin,
        "name": name,
        "sector": "Manufacturing",
        "as_of_date": as_of,
        "enrichment_tier": tier,
        "dimensions": {
            "execution_growth": {"score": e, "evidence": "ev"},
            "cash_conversion": {"score": c, "evidence": "ev"},
            "qualification": {"score": q, "evidence": "ev"},
            "repeatability": {"score": r, "evidence": "ev"},
            "garp_valuation": {"score": g, "evidence": "ev"},
            "roce_discipline": {"score": ro, "evidence": "ev"},
        },
    })
    out["as_of_date"] = as_of
    out["enrichment_tier"] = tier
    return out


def test_qa_diff_gates_and_atomic_publish(tmp_path):
    master = {
        "INE001A01001": {"canonical_sector": "Manufacturing", "archetype": "complex_mfg_pharma"},
        "INE002A01002": {"canonical_sector": "Manufacturing", "archetype": "complex_mfg_pharma"},
    }
    prev_cards = {
        "INE001A01001": _card("INE001A01001", "ALPHA", (3, 3, 3, 3, 2, 3), "2026-12-01", "cited_top250"),
    }
    # Stage jump >=2 (Stage 4 -> Stage 1) WITHOUT a newer filing date (same 2026-12-01) + new value_trap_risk
    cand_cards = {
        "INE001A01001": _card("INE001A01001", "ALPHA", (1, 1, 3, 1, 2, 1), "2026-12-01", "cited_top250"),
        "INE002A01002": _card("INE002A01002", "BETA", (2, 2, 2, 2, 2, 2), "2026-12-15", "financial_only"),
    }
    prev = _bundle("2026-12-01T00:00:00Z", prev_cards, master)
    cand = _bundle("2026-12-20T06:00:00Z", cand_cards, master)

    stale_macro = MacroFreshnessReport("2026-12-20", ("us_10y_yield_pct",), {"china_ppi_yoy_pct": 60}, (), 17)
    bad_diff = diff_snapshot_bundles(
        cand,
        prev,
        macro_freshness=stale_macro,
        min_coverage_pct=100.0,
        max_unexplained_stage_jumps=0,
        max_stale_macro_count=0,
    )
    assert bad_diff.passed is False
    assert len(bad_diff.gate_failures) == 2  # unexplained jump + stale macro (coverage is 100%)
    assert bad_diff.new_value_traps == ("INE001A01001",)
    assert bad_diff.added_isins == ("INE002A01002",)
    assert bad_diff.enrichment_tier_counts == {"cited_top250": 1, "financial_only": 1}

    snaps_dir = tmp_path / "snapshots"
    with pytest.raises(SnapshotGateError):
        publish_snapshot_bundle(cand, snapshots_dir=snaps_dir, diff=bad_diff, force=False)

    # With newer date and fresh macro -> gate passes cleanly
    clean_cards = {
        "INE001A01001": _card("INE001A01001", "ALPHA", (1, 1, 3, 1, 2, 1), "2026-12-19", "cited_top250"),
        "INE002A01002": _card("INE002A01002", "BETA", (2, 2, 2, 2, 2, 2), "2026-12-15", "financial_only"),
    }
    clean_cand = _bundle("2026-12-20T06:00:00Z", clean_cards, master)
    good_diff = diff_snapshot_bundles(clean_cand, prev, min_coverage_pct=100.0, max_unexplained_stage_jumps=0)
    assert good_diff.passed is True

    paths = publish_snapshot_bundle(clean_cand, snapshots_dir=snaps_dir, diff=good_diff)
    assert paths.latest_path.is_file()
    assert paths.archive_path.is_file()
    assert json.loads(paths.qa_report_path.read_text(encoding="utf-8"))["passed"] is True

    loaded = load_bundle_from_file(paths.latest_path)
    assert loaded.snapshot_version == "2026-12-20T06:00:00Z"


def test_publish_snapshot_cli_pipeline_end_to_end(tmp_path):
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    Base.metadata.create_all(engine)
    maker = sessionmaker(engine, expire_on_commit=False)

    data_dir = tmp_path / "data"
    outputs_dir = tmp_path / "outputs"
    data_dir.mkdir(parents=True)
    outputs_dir.mkdir(parents=True)

    nifty_csv = tmp_path / "nifty500.csv"
    nifty_csv.write_text(
        "Company Name,Industry,Symbol,Series,ISIN Code,Basic Industry\n"
        "Infosys Ltd.,Information Technology,INFY,EQ,INE009A01021,Computers - Software & Consulting\n"
        "HDFC Bank Ltd.,Financial Services,HDFCBANK,EQ,INE040A01034,Private Sector Bank\n",
        encoding="utf-8",
    )
    metrics_csv = tmp_path / "company_metrics.csv"
    metrics_csv.write_text(
        "isin,name,sector,as_of_date,rev_growth_yoy_pct,ebitda_growth_yoy_pct,pat_growth_yoy_pct,roce_pct,roe_pct,cfo_inr_cr,ebitda_inr_cr,fcf_inr_cr,gnpa_pct,pe_ratio,fwd_pe_ratio\n"
        "INE009A01021,INFOSYS LTD,Digital & IT Services,2026-12-15,16.0,18.0,17.0,28.0,30.0,25000,32000,22000,,24.0,21.0\n"
        "INE040A01034,HDFC BANK LTD,Banking & Finance,2026-12-15,15.0,,18.0,,16.8,,,,1.3,19.0,17.0\n",
        encoding="utf-8",
    )

    rc = run_publish_pipeline(
        data_dir=data_dir,
        outputs_dir=outputs_dir,
        nifty500_csv=nifty_csv,
        metrics_csv=metrics_csv,
        min_coverage_pct=100.0,
        session_factory=maker,
    )
    assert rc == 0
    latest = data_dir / "snapshots" / "latest.json"
    assert latest.is_file()

    bundle = load_bundle_from_file(latest)
    assert len(bundle.sector_views) == 35
    resp = diagnose_portfolio(
        bundle,
        schemas.DiagnoseRequest(
            risk_band="medium",
            holdings=[
                schemas.DiagnoseHoldingIn(isin="INE009A01021", name="INFOSYS LTD", quantity=100, buy_value=150000, current_value=180000),
                schemas.DiagnoseHoldingIn(isin="INE040A01034", name="HDFC BANK LTD", quantity=100, buy_value=160000, current_value=175000),
            ],
        ),
    )
    assert resp.metadata.scored_coverage_pct == 100.0
    assert resp.metadata.latency_ms < 200.0
    assert {h.isin: h.status for h in resp.holdings} == {"INE009A01021": "scored", "INE040A01034": "scored"}
