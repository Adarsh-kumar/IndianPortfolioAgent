from __future__ import annotations

import pandas as pd
from sqlalchemy import select
from sqlalchemy.orm import Session

from indian_portfolio_agent.acquire.sources.pilot_equity_feed import extract_metrics_from_yfinance_data
from indian_portfolio_agent.analysis.trend_patterns import analyze_execution_trend
from indian_portfolio_agent.api.schemas import DiagnoseHoldingIn, DiagnoseRequest
from indian_portfolio_agent.db.models import Base, CompanyMetricHistory
from indian_portfolio_agent.db.session import make_engine
from indian_portfolio_agent.portfolio.diagnostic_service import diagnose_portfolio
from indian_portfolio_agent.portfolio.pms_service import import_company_metric_rows
from indian_portfolio_agent.portfolio.snapshot_store import build_bundle_from_local_state


def test_trend_patterns_harvest_inflection_lookahead_and_insufficient_history():
    # Insufficient history guard
    thin = analyze_execution_trend(
        [{"period_type": "quarterly", "period_end": "2026-09-30", "metrics": {"rev_growth_yoy_pct": 20.0}}],
        as_of_date="2026-12-21",
    )
    assert thin.trend_regime == "INSUFFICIENT_HISTORY"

    # Accelerating quarterly sales + YoY margin expansion + Capex harvest inflection + Deleveraging + Bullish DMA
    records = [
        {"period_type": "quarterly", "period_end": "2025-12-31", "published_at": "2026-02-10", "metrics": {"rev_growth_yoy_pct": 7.0, "margin_delta_yoy_bps": 20}},
        {"period_type": "quarterly", "period_end": "2026-03-31", "published_at": "2026-05-15", "metrics": {"rev_growth_yoy_pct": 9.0, "margin_delta_yoy_bps": 50}},
        {"period_type": "quarterly", "period_end": "2026-06-30", "published_at": "2026-08-12", "metrics": {"rev_growth_yoy_pct": 16.0, "margin_delta_yoy_bps": 140}},
        {"period_type": "quarterly", "period_end": "2026-09-30", "published_at": "2026-11-12", "metrics": {"rev_growth_yoy_pct": 22.0, "margin_delta_yoy_bps": 190}},
        # Future quarter should be invisible as of 2026-12-21
        {"period_type": "quarterly", "period_end": "2026-12-31", "published_at": "2027-02-10", "metrics": {"rev_growth_yoy_pct": -30.0, "margin_delta_yoy_bps": -500}},
        {"period_type": "annual", "period_end": "2024-03-31", "published_at": "2024-05-30", "metrics": {"roce_pct": 11.0, "capex_to_revenue_pct": 16.0, "asset_turnover": 0.8, "fcf_inr_cr": -120.0, "net_debt_to_ebitda": 2.4, "ebitda_inr_cr": 300.0, "wc_days": 85.0}},
        {"period_type": "annual", "period_end": "2025-03-31", "published_at": "2025-05-30", "metrics": {"roce_pct": 12.2, "capex_to_revenue_pct": 14.0, "asset_turnover": 0.9, "fcf_inr_cr": -40.0, "net_debt_to_ebitda": 1.8, "ebitda_inr_cr": 360.0, "wc_days": 82.0}},
        {"period_type": "annual", "period_end": "2026-03-31", "published_at": "2026-05-30", "metrics": {"roce_pct": 16.8, "capex_to_revenue_pct": 7.5, "asset_turnover": 1.15, "fcf_inr_cr": 210.0, "net_debt_to_ebitda": 0.9, "ebitda_inr_cr": 480.0, "wc_days": 78.0}},
        {"period_type": "technical", "period_end": "2026-12-20", "published_at": "2026-12-20", "metrics": {"close_price": 540.0, "dma_50": 510.0, "dma_200": 470.0}},
    ]

    summary = analyze_execution_trend(records, as_of_date="2026-12-21", pe_ratio=28.0, debt_to_equity=0.35)
    assert summary.quarterly_periods == 4  # Future quarter excluded by published_at <= as_of_date
    assert summary.annual_periods == 3
    assert summary.trend_regime == "HARVEST_INFLECTION"
    assert "EARNINGS_ACCELERATING" in summary.detected_patterns
    assert "MARGIN_EXPANSION_STREAK" in summary.detected_patterns
    assert "HARVEST_INFLECTION" in summary.detected_patterns
    assert "DELEVERAGING_COMPOUNDER" in summary.detected_patterns
    assert summary.dma_state == "BULLISH_50_ABOVE_200"
    assert summary.divergence_signal == "CONFIRMED_UPTREND"

    # Same strong fundamentals + price below 200 DMA -> FUNDAMENTAL_PRICE_DISLOCATION
    bear_dma_records = [r for r in records if r["period_type"] != "technical"] + [
        {"period_type": "technical", "period_end": "2026-12-20", "published_at": "2026-12-20", "metrics": {"close_price": 410.0, "dma_50": 430.0, "dma_200": 465.0}}
    ]
    dislocated = analyze_execution_trend(bear_dma_records, as_of_date="2026-12-21", pe_ratio=24.0, debt_to_equity=0.35)
    assert dislocated.dma_state == "BEARISH_50_BELOW_200"
    assert dislocated.divergence_signal == "FUNDAMENTAL_PRICE_DISLOCATION"


def test_trend_patterns_detects_narrative_outrunning_numbers_and_wc_stretch():
    records = [
        {"period_type": "quarterly", "period_end": "2025-12-31", "metrics": {"rev_growth_yoy_pct": 28.0, "margin_delta_yoy_bps": 40}},
        {"period_type": "quarterly", "period_end": "2026-03-31", "metrics": {"rev_growth_yoy_pct": 24.0, "margin_delta_yoy_bps": -80}},
        {"period_type": "quarterly", "period_end": "2026-06-30", "metrics": {"rev_growth_yoy_pct": 16.0, "margin_delta_yoy_bps": -180}},
        {"period_type": "quarterly", "period_end": "2026-09-30", "metrics": {"rev_growth_yoy_pct": 12.0, "margin_delta_yoy_bps": -220}},
        {"period_type": "annual", "period_end": "2024-03-31", "metrics": {"roce_pct": 18.0, "capex_inr_cr": 300.0, "cfo_inr_cr": 250.0, "ebitda_inr_cr": 400.0, "wc_days": 85.0}},
        {"period_type": "annual", "period_end": "2025-03-31", "metrics": {"roce_pct": 14.5, "capex_inr_cr": 380.0, "cfo_inr_cr": 180.0, "ebitda_inr_cr": 410.0, "wc_days": 115.0}},
        {"period_type": "annual", "period_end": "2026-03-31", "metrics": {"roce_pct": 10.2, "capex_inr_cr": 420.0, "cfo_inr_cr": 140.0, "ebitda_inr_cr": 420.0, "wc_days": 162.0}},
        {"period_type": "technical", "period_end": "2026-12-20", "metrics": {"close_price": 1250.0, "dma_50": 1180.0, "dma_200": 980.0}},
    ]
    out = analyze_execution_trend(records, as_of_date="2026-12-21", pe_ratio=58.0, debt_to_equity=0.9)
    assert "DECELERATING_GROWTH" in out.detected_patterns
    assert "PROFITLESS_GROWTH" in out.detected_patterns
    assert "CHRONIC_CAPITAL_SINK" in out.detected_patterns
    assert "SILENT_WC_STRETCH" in out.detected_patterns
    assert out.trend_regime == "DETERIORATING"
    assert out.dma_state == "BULLISH_50_ABOVE_200"
    assert out.divergence_signal == "NARRATIVE_OUTRUNNING_NUMBERS"


def test_yfinance_history_persistence_and_end_to_end_snapshot_trends(tmp_path):
    # 6 quarters -> computes 2 YoY points + 6 raw quarterly periods
    q_inc = pd.DataFrame(
        {
            "2026-09-30": [650e7, 130e7, 85e7],
            "2026-06-30": [610e7, 118e7, 76e7],
            "2026-03-31": [560e7, 100e7, 65e7],
            "2025-12-31": [530e7, 92e7, 58e7],
            "2025-09-30": [500e7, 82e7, 50e7],
            "2025-06-30": [510e7, 84e7, 52e7],
        },
        index=["Total Revenue", "EBITDA", "Net Income"],
    )
    inc = pd.DataFrame(
        {
            "2026-03-31": [2200e7, 420e7, 360e7, 20e7, 240e7],
            "2025-03-31": [1800e7, 310e7, 250e7, 35e7, 170e7],
            "2024-03-31": [1500e7, 230e7, 175e7, 45e7, 120e7],
        },
        index=["Total Revenue", "EBITDA", "EBIT", "Interest Expense", "Net Income"],
    )
    bs = pd.DataFrame(
        {
            "2026-03-31": [2200e7, 400e7, 1400e7, 250e7, 180e7, 300e7, 120e7, 90e7],
            "2025-03-31": [2050e7, 380e7, 1200e7, 450e7, 100e7, 280e7, 110e7, 85e7],
            "2024-03-31": [1900e7, 350e7, 1000e7, 600e7, 80e7, 250e7, 100e7, 80e7],
        },
        index=[
            "Total Assets", "Current Liabilities", "Stockholders Equity", "Total Debt",
            "Cash And Cash Equivalents", "Accounts Receivable", "Inventory", "Accounts Payable",
        ],
    )
    cf = pd.DataFrame(
        {
            "2026-03-31": [360e7, -140e7],
            "2025-03-31": [240e7, -260e7],
            "2024-03-31": [170e7, -240e7],
        },
        index=["Operating Cash Flow", "Capital Expenditure"],
    )
    # 220 trading days upward-trending close prices -> 50 DMA > 200 DMA and close > 200 DMA
    dates = pd.date_range("2026-01-01", periods=220, freq="B")
    closes = [300.0 + i * 1.2 for i in range(220)]
    price_df = pd.DataFrame({"Close": closes}, index=dates)

    extracted = extract_metrics_from_yfinance_data(
        isin="INE000T01001",
        symbol="COMPOUNDCO",
        name="Compounder Precision Ltd.",
        sector="Manufacturing",
        archetype="complex_mfg_pharma",
        info={"trailingPE": 32.0, "forwardPE": 25.0, "enterpriseToEbitda": 21.0},
        income_stmt=inc,
        quarterly_income_stmt=q_inc,
        balance_sheet=bs,
        cashflow=cf,
        price_history=price_df,
        as_of_date="2026-12-21",
    )
    assert "history_records" in extracted
    assert len(extracted["history_records"]) == 10  # 6 quarterly + 3 annual + 1 technical

    db_path = tmp_path / "hist.db"
    engine = make_engine(f"sqlite:///{db_path}")
    Base.metadata.create_all(engine)

    with Session(engine) as session:
        import_company_metric_rows(session, [extracted], source="yfinance_pilot")
        stored_hist = list(session.scalars(select(CompanyMetricHistory)))
        assert len(stored_hist) == 10

        (tmp_path / "house_policy_thesis.yaml").write_text("theses: []\n", encoding="utf-8")
        (tmp_path / "policy_claims.yaml").write_text("claims: []\n", encoding="utf-8")
        (tmp_path / "security_master.csv").write_text(
            "isin,symbol,name,canonical_sector,archetype,sub_sector,value_chain_role\n"
            "INE000T01001,COMPOUNDCO,Compounder Precision Ltd.,Manufacturing,complex_mfg_pharma,industrial_precision_mfg,upstream_producer\n",
            encoding="utf-8",
        )

        bundle = build_bundle_from_local_state(
            session,
            data_dir=tmp_path,
            outputs_dir=tmp_path / "out",
            include_research_cache=False,
        )

    sc = bundle.company_scorecards["INE000T01001"]
    assert sc["execution_trend"]["trend_regime"] in {"HARVEST_INFLECTION", "ACCELERATING"}
    assert sc["execution_trend"]["dma_state"] == "BULLISH_50_ABOVE_200"

    sub_view = bundle.sub_sector_execution["industrial_precision_mfg"]
    assert sub_view.pct_accelerating_or_inflecting == 100.0
    assert sub_view.pct_above_200dma == 100.0
    assert sub_view.breadth_regime == "CYCLE_BROADENING"

    resp = diagnose_portfolio(
        bundle,
        DiagnoseRequest(
            risk_band="medium",
            holdings=[
                DiagnoseHoldingIn(
                    isin="INE000T01001",
                    name="Compounder Precision Ltd.",
                    buy_value=200_000,
                    current_value=260_000,
                )
            ],
        ),
    )
    h = resp.holdings[0]
    assert h.trend_regime in {"HARVEST_INFLECTION", "ACCELERATING"}
    assert h.dma_state == "BULLISH_50_ABOVE_200"
    assert h.divergence_signal == "CONFIRMED_UPTREND"
    assert "HARVEST_INFLECTION" in h.trend_patterns
