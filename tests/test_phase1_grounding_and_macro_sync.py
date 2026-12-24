from __future__ import annotations

from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from indian_portfolio_agent.acquire.sources.macro_feeds import (
    FredSeriesSpec,
    derive_yoy_pct_row,
    parse_fred_csv,
)
from indian_portfolio_agent.db.models import Base, MacroIndicator
from indian_portfolio_agent.portfolio.grounding import derive_company_payload_from_metrics
from indian_portfolio_agent.retrieve.macro_sync import (
    audit_macro_freshness,
    sync_fred_macro_to_db,
    upsert_macro_rows,
)


def test_tiered_qr_financial_only_fallback_avoids_false_stage_zero():
    # Healthy non-Top250 firm with CSV financials only (no manual qualification_score / repeatability_score)
    # E=2 (+20% rev/EBITDA), C=3 (CFO/EBITDA=0.80 & FCF>0), Q=2 (ROCE 18.5 >= 12), R=2 (E>=2), G=3 (PE 18<22), Ro=3 (18.5>=18)
    # learning_score = (50 + 60 + 30 + 30 + 45 + 30) / 3 = 245 / 3 = 81.7
    healthy = derive_company_payload_from_metrics({
        "isin": "INE000FIN001",
        "name": "FINANCIAL ONLY COMPOUNDER",
        "sector": "Manufacturing",
        "rev_growth_yoy_pct": 20.0,
        "ebitda_growth_yoy_pct": 21.0,
        "roce_pct": 18.5,
        "cfo_inr_cr": 160.0,
        "ebitda_inr_cr": 200.0,
        "fcf_inr_cr": 80.0,
        "fwd_ev_ebitda": 18.0,
    }, provenance="indexed")
    assert healthy["enrichment_tier"] == "financial_only"
    assert healthy["dimensions"]["qualification"]["score"] == 2
    assert "[Financial-Only]" in healthy["dimensions"]["qualification"]["evidence"]
    assert healthy["company_stage"] == 4
    assert healthy["learning_score"] == 81.7

    # Weak speculative stock with negative growth and low ROCE -> still gated to Stage 0
    weak = derive_company_payload_from_metrics({
        "isin": "INE000WEAK01",
        "name": "WEAK MICROCAP",
        "sector": "Manufacturing",
        "rev_growth_yoy_pct": -5.0,
        "roce_pct": 6.0,
        "cfo_inr_cr": -10.0,
    }, provenance="indexed")
    assert weak["enrichment_tier"] == "financial_only"
    assert weak["dimensions"]["qualification"]["score"] == 1
    assert weak["company_stage"] == 0

    # Top-250 explicitly cited stock -> cited_top250
    cited = derive_company_payload_from_metrics({
        "isin": "INE794A01010",
        "name": "NEULAND LABS",
        "sector": "Pharmaceuticals",
        "rev_growth_yoy_pct": 37.1,
        "ebitda_growth_yoy_pct": 76.0,
        "roce_pct": 22.5,
        "cfo_inr_cr": 420.0,
        "ebitda_inr_cr": 603.0,
        "fcf_inr_cr": 150.0,
        "fwd_ev_ebitda": 24.0,
        "qualification_score": 3,
        "repeatability_score": 3,
    })
    assert cited["enrichment_tier"] == "cited_top250"


def test_fred_csv_parsing_yoy_derivation_sync_and_freshness_audit():
    spec_oas = FredSeriesSpec("us_hy_oas_bps", "BAMLH0A0HYM2", "US", "bps", scale=100.0)
    oas_csv = "observation_date,BAMLH0A0HYM2\n2026-12-16,.\n2026-12-17,3.25\n2026-12-18,3.18\n"
    oas_rows = parse_fred_csv(oas_csv, spec_oas)
    assert len(oas_rows) == 2
    assert oas_rows[-1]["value"] == 318.0
    assert oas_rows[-1]["unit"] == "bps"

    spec_fx = FredSeriesSpec("usd_inr", "DEXINUS", "IN", "INR")
    fx_csv = (
        "observation_date,DEXINUS\n"
        "2025-12-18,84.00\n"
        "2026-06-15,86.50\n"
        "2026-12-18,89.00\n"
    )
    fx_rows = parse_fred_csv(fx_csv, spec_fx)
    yoy = derive_yoy_pct_row(
        fx_rows, target_series_id="usd_inr_yoy_pct", market="IN", source="FRED:DEXINUS_YOY"
    )
    assert yoy is not None
    # (89.00 / 84.00 - 1) * 100 = 5.95238... -> 5.95
    assert yoy["value"] == 5.95
    assert yoy["obs_date"] == "2026-12-18"

    class _FakeClient:
        def get_text(self, url: str) -> str:
            if "id=DEXINUS" in url:
                return fx_csv
            if "id=BAMLH0A0HYM2" in url:
                return oas_csv
            if "id=DGS10" in url:
                return "observation_date,DGS10\n2026-12-18,4.25\n"
            if "id=FEDFUNDS" in url:
                return "observation_date,FEDFUNDS\n2026-12-01,4.33\n"
            if "id=DCOILBRENTEU" in url:
                return "observation_date,DCOILBRENTEU\n2026-12-18,74.2\n"
            if "id=DTWEXBGS" in url:
                return "observation_date,DTWEXBGS\n2026-12-18,125.4\n"
            if "id=DEXCHUS" in url:
                return "observation_date,DEXCHUS\n2026-12-18,7.28\n"
            raise AssertionError(f"unexpected url {url}")

    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    Base.metadata.create_all(engine)
    maker = sessionmaker(engine, expire_on_commit=False)

    with maker() as s:
        res1 = sync_fred_macro_to_db(s, client=_FakeClient())
        res2 = sync_fred_macro_to_db(s, client=_FakeClient())
        assert res1.upserted_count == 8  # 7 FRED series + derived usd_inr_yoy_pct
        assert res2.upserted_count == 8
        total_rows = len(list(s.scalars(select(MacroIndicator))))
        assert total_rows == 8  # idempotent upsert: zero duplicate rows

        # Add 1 stale monthly series (>45d SLA as of 2026-12-20)
        upsert_macro_rows(s, [{
            "series_id": "china_ppi_yoy_pct",
            "market": "CHINA",
            "obs_date": "2026-10-01",
            "value": -2.1,
            "unit": "%",
            "source": "NBS",
        }])
        s.commit()

        rep = audit_macro_freshness(s, as_of_date="2026-12-20")
        assert rep.coverage_count == 9
        assert "us_10y_yield_pct" in rep.fresh_series
        assert "usd_inr_yoy_pct" in rep.fresh_series
        assert "china_ppi_yoy_pct" in rep.stale_series
        assert rep.stale_series["china_ppi_yoy_pct"] == 80
        assert "india_cpi_yoy_pct" in rep.missing_series
