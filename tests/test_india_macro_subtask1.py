from __future__ import annotations

import json

from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from indian_portfolio_agent.acquire.sources.india_macro import (
    parse_mospi_cpi_payload,
    parse_pib_cpi_press_release,
    parse_rbi_homepage_rates,
)
from indian_portfolio_agent.analysis.macro_regime import GlobalMacroSnapshot, IndicatorPoint, assess_macro_regime
from indian_portfolio_agent.db.models import Base, MacroIndicator
from indian_portfolio_agent.retrieve.macro_sync import audit_macro_freshness, sync_india_macro_to_db

_RBI_HTML_SAMPLE = """
<html><body>
<table>
  <tr><td>Policy Repo Rate</td><td>: 6.00%</td></tr>
  <tr><td>Bank Rate</td><td>: 6.25%</td></tr>
</table>
<table>
  <tr><td>6.20% GS 2029</td><td>: 6.8433% #</td></tr>
  <tr><td>6.94% GS 2036</td><td>: 7.2289% #</td></tr>
  <tr><td>7.06% GS 2041</td><td>: 7.3919% #</td></tr>
  <tr><td colspan="2"># as on December 18, 2026</td></tr>
</table>
</body></html>
"""

_MOSPI_CPI_SAMPLE = {
    "data": [
        {
            "base_year": "2024",
            "series": "Current",
            "year": "2026",
            "month": "November",
            "state": "All India",
            "sector": "Rural",
            "division": "CPI (General)",
            "group": None,
            "index": "111.18",
            "inflation": "6.74",
        },
        {
            "base_year": "2024",
            "series": "Current",
            "year": "2026",
            "month": "November",
            "state": "All India",
            "sector": "Combined",
            "division": "Food and beverages",
            "group": None,
            "index": "113.44",
            "inflation": "9.04",
        },
        {
            "base_year": "2024",
            "series": "Current",
            "year": "2026",
            "month": "November",
            "state": "All India",
            "sector": "Combined",
            "division": "CPI (General)",
            "group": None,
            "index": "110.43",
            "inflation": "6.17",
        },
    ]
}


def test_parse_rbi_homepage_rates_picks_10y_benchmark_and_repo():
    rows = parse_rbi_homepage_rates(_RBI_HTML_SAMPLE)
    by_id = {r["series_id"]: r for r in rows}

    assert set(by_id) == {"rbi_repo_rate_pct", "in_10y_yield_pct"}
    assert by_id["rbi_repo_rate_pct"]["value"] == 6.0
    assert by_id["rbi_repo_rate_pct"]["obs_date"] == "2026-12-18"
    assert by_id["in_10y_yield_pct"]["value"] == 7.2289
    assert "GS 2036" in by_id["in_10y_yield_pct"]["source"]
    assert by_id["in_10y_yield_pct"]["obs_date"] == "2026-12-18"


def test_parse_mospi_cpi_and_pib_fallback_filter_for_all_india_combined_general():
    rows = parse_mospi_cpi_payload(_MOSPI_CPI_SAMPLE)
    assert len(rows) == 1
    assert rows[0]["series_id"] == "india_cpi_yoy_pct"
    assert rows[0]["value"] == 6.17
    assert rows[0]["obs_date"] == "2026-11-30"
    assert rows[0]["source"] == "MOSPI:CPI_2024"

    pib_text = (
        "Consumer Price Index Numbers for November 2026: "
        "Year-on-year inflation rate based on All India CPI (Combined) for November 2026 "
        "stood at 6.17%."
    )
    pib_row = parse_pib_cpi_press_release(pib_text, published_date="2026-12-14")
    assert pib_row is not None
    assert pib_row["value"] == 6.17
    assert pib_row["obs_date"] == "2026-11-30"


def test_sync_india_macro_to_db_idempotent_and_closes_carry_spread():
    class _FakeClient:
        def get_text(self, url: str) -> str:
            if url == "https://www.rbi.org.in/":
                return _RBI_HTML_SAMPLE
            if "getCPIData" in url:
                return json.dumps(_MOSPI_CPI_SAMPLE)
            raise AssertionError(f"unexpected url: {url}")

    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    Base.metadata.create_all(engine)
    maker = sessionmaker(engine, expire_on_commit=False)

    with maker() as s:
        r1 = sync_india_macro_to_db(s, client=_FakeClient())
        r2 = sync_india_macro_to_db(s, client=_FakeClient())
        assert r1.upserted_count == 3
        assert r2.upserted_count == 3
        assert len(list(s.scalars(select(MacroIndicator)))) == 3

        rep = audit_macro_freshness(s, as_of_date="2026-12-21")
        assert "rbi_repo_rate_pct" in rep.fresh_series
        assert "in_10y_yield_pct" in rep.fresh_series
        assert "india_cpi_yoy_pct" in rep.fresh_series

    assess = assess_macro_regime(GlobalMacroSnapshot(
        as_of_date="2026-12-21",
        us_10y_yield_pct=IndicatorPoint(4.979, "2026-12-18", "indexed"),
        in_10y_yield_pct=IndicatorPoint(7.2289, "2026-12-18", "indexed"),
        rbi_repo_rate_pct=IndicatorPoint(6.0, "2026-12-18", "indexed"),
        india_cpi_yoy_pct=IndicatorPoint(6.17, "2026-11-30", "indexed"),
    ))
    assert assess.in_us_10y_spread_bps == 225.0
    assert assess.rates_carry_regime == "TIGHT_NARROW_CARRY"
