from __future__ import annotations

import json

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from indian_portfolio_agent.cli.analyse_stock import run_stock_cli
from indian_portfolio_agent.db.models import Base, CompanyMetric, CompanyQualitative
from indian_portfolio_agent.portfolio.snapshot_publisher import diff_snapshot_bundles
from indian_portfolio_agent.portfolio.snapshot_store import build_bundle_from_local_state, write_bundle_to_file
from indian_portfolio_agent.portfolio.stock_service import (
    diagnose_single_stock,
    resolve_stock_isin,
    verify_single_stock,
)


def test_single_stock_diagnose_verify_and_qa_data_mix(tmp_path):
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

        def _fake_web(isin, name, sector, brief):
            return {
                "isin": isin,
                "name": name,
                "sector": sector,
                "qualification_score": 3,
                "qualification_evidence": "Zone-4 commissioned with multi-year integration deal.",
                "repeatability_score": 3,
                "repeatability_evidence": "15-year LTSA signed.",
                "policy_promise_checks": [
                    {"claim_or_theme": "Zone-4 ramp", "status": "confirmed", "evidence": "FY27 operational"}
                ],
                "summary": "Quant+Qual verified.",
            }

        dossier, refreshed_bundle = verify_single_stock(
            s,
            "AARTIIND",
            data_dir=tmp_path,
            outputs_dir=tmp_path / "out",
            force_refresh=True,
            web_fn=_fake_web,
        )
        assert dossier is not None
        assert dossier["isin"] == "INE769A01020"
        assert dossier["data_mix"] == "mixed"
        assert dossier["enrichment_tier"] == "cited_top250"
        assert dossier["dimensions"]["qualification"]["score"] == 3
        assert dossier["financial_ratios"]["roce_pct"] == 9.5
        assert len(dossier["policy_promise_checks"]) == 1

        qual = s.get(CompanyQualitative, "INE769A01020")
        assert qual is not None

        diff = diff_snapshot_bundles(refreshed_bundle)
        assert diff.data_mix_counts.get("mixed") == 1

        # CLI reads snapshot cleanly without web calls
        snap_path = tmp_path / "snapshots" / "latest.json"
        write_bundle_to_file(refreshed_bundle, snap_path)
        assert resolve_stock_isin("aarti industries", refreshed_bundle.security_master) == "INE769A01020"
        assert run_stock_cli("AARTIIND", verify=False, as_json=True, data_dir=tmp_path, outputs_dir=tmp_path / "out") == 0
        assert diagnose_single_stock(refreshed_bundle, "UNKNOWN_XYZ") is None
