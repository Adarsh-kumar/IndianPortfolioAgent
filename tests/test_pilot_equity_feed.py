from __future__ import annotations

from indian_portfolio_agent.acquire.sources.pilot_equity_feed import (
    extract_metrics_from_yfinance_data,
)
from indian_portfolio_agent.portfolio.grounding import derive_company_payload_from_metrics


class _FakeDF:
    """Minimal pandas-DataFrame-like stub so unit tests run offline without pandas."""

    def __init__(self, data: dict[str, list[float]]) -> None:
        self.index = list(data.keys())
        num_cols = max((len(v) for v in data.values()), default=0)
        self.columns = [f"c{i}" for i in range(num_cols)]
        self.empty = num_cols == 0
        self._data = data

        class _Loc:
            def __init__(self, parent: _FakeDF) -> None:
                self._p = parent

            def __getitem__(self, key):
                row_name, col_name = key
                col_idx = self._p.columns.index(col_name)
                return self._p._data[row_name][col_idx]

        self.loc = _Loc(self)


def test_extract_metrics_from_yfinance_data_and_score_deterministically():
    q_inc = _FakeDF({
        "Total Revenue": [1200e7, 1150e7, 1100e7, 1050e7, 1000e7],   # +20% YoY
        "EBITDA": [300e7, 280e7, 270e7, 260e7, 240e7],               # +25% YoY
        "Net Income": [200e7, 190e7, 180e7, 170e7, 160e7],           # +25% YoY
    })
    ann_inc = _FakeDF({
        "Total Revenue": [4500e7, 3800e7],
        "EBITDA": [1100e7, 900e7],
        "EBIT": [900e7, 720e7],
        "Net Income": [700e7, 560e7],
    })
    bs = _FakeDF({
        "Total Assets": [5000e7, 4500e7],
        "Current Liabilities": [1000e7, 900e7],  # CapEmp = 4000 Cr -> ROCE = 900/4000 = 22.5%
        "Accounts Receivable": [600e7, 500e7],
        "Inventory": [400e7, 350e7],
        "Accounts Payable": [300e7, 250e7],      # WC = (600+400-300)/4500 * 365 = 56.8 days
    })
    cf = _FakeDF({
        "Operating Cash Flow": [900e7, 750e7],   # 900 Cr CFO
        "Capital Expenditure": [-200e7, -150e7], # FCF = 900 - 200 = 700 Cr
    })
    info = {
        "returnOnEquity": 0.21,
        "trailingPE": 26.0,
        "forwardPE": 21.0,
        "enterpriseToEbitda": 18.5,
    }

    row = extract_metrics_from_yfinance_data(
        isin="INE009A01021",
        symbol="INFY",
        name="Infosys Ltd.",
        sector="Digital & IT Services",
        archetype="consumer_platform",
        info=info,
        income_stmt=ann_inc,
        quarterly_income_stmt=q_inc,
        balance_sheet=bs,
        cashflow=cf,
        as_of_date="2026-12-20",
    )
    assert row["rev_growth_yoy_pct"] == 20.0
    assert row["ebitda_growth_yoy_pct"] == 25.0
    assert row["roce_pct"] == 22.5
    assert row["cfo_inr_cr"] == 900.0
    assert row["fcf_inr_cr"] == 700.0
    assert row["wc_days"] == 56.8
    assert row["ltm_ev_ebitda"] == 18.5

    # Check end-to-end deterministic scoring with Financial-Only fallback
    # E=3 (ebitda_g 25% & rev 20%>=15), C=3 (CFO/EBITDA=0.82>=0.7 & FCF>0),
    # Q=2 (ROCE 22.5>=12), R=3 (E==3 & C>=2), G=3 (LTM EV/EBITDA 18.5<30), Ro=3 (ROCE 22.5>=18)
    # learning_score = (75 + 60 + 30 + 45 + 45 + 30) / 3 = 285 / 3 = 95.0, Stage 4
    scored = derive_company_payload_from_metrics(row, provenance="indexed")
    assert scored["enrichment_tier"] == "financial_only"
    assert scored["learning_score"] == 95.0
    assert scored["company_stage"] == 4


def test_usd_financial_currency_adr_conversion_and_financial_only_megacap_gates():
    from indian_portfolio_agent.analysis.company_scorecard import default_archetype_for_sector

    assert default_archetype_for_sector("Services (General)") == "consumer_platform"

    # INFY-style USD financialCurrency with INR market quote:
    # EBITDA $5.0B, CFO $4.0B, EV ₹7,50,000 Cr (750000e7 INR), usd_inr = 89.0
    # -> ebitda_inr_cr = 500 * 89 = 44,500 Cr; ev/ebitda = 750,000 / 44,500 = 16.85x (NOT 908x!)
    q_inc = _FakeDF({
        "Total Revenue": [5.4e9, 5.2e9, 5.0e9, 4.8e9, 4.6e9],   # +17.4% YoY
        "EBITDA": [1.3e9, 1.25e9, 1.2e9, 1.15e9, 1.1e9],         # +18.2% YoY -> E=2
    })
    ann_inc = _FakeDF({
        "Total Revenue": [19e9, 18e9],
        "EBITDA": [5.0e9, 4.6e9],
        "EBIT": [4.2e9, 3.8e9],
    })
    cf = _FakeDF({"Operating Cash Flow": [4.0e9, 3.5e9], "Capital Expenditure": [-0.3e9, -0.25e9]})
    bs = _FakeDF({"Total Assets": [16e9, 15e9], "Current Liabilities": [4e9, 3.8e9]})
    infy_row = extract_metrics_from_yfinance_data(
        isin="INE009A01021",
        symbol="INFY",
        name="Infosys Ltd.",
        sector="Digital & IT Services",
        archetype="consumer_platform",
        info={
            "currency": "INR",
            "financialCurrency": "USD",
            "enterpriseValue": 750000e7,
            "enterpriseToEbitda": 908.11,
            "trailingPE": 25.0,
            "returnOnEquity": 0.30,
        },
        income_stmt=ann_inc,
        quarterly_income_stmt=q_inc,
        balance_sheet=bs,
        cashflow=cf,
        usd_inr=89.0,
    )
    assert infy_row["cfo_inr_cr"] == 35600.0  # 400 Cr USD * 89
    assert infy_row["ebitda_inr_cr"] == 44500.0
    assert infy_row["ltm_ev_ebitda"] == 16.85
    infy_scored = derive_company_payload_from_metrics(infy_row, provenance="indexed")
    assert "priced_for_perfection" not in infy_scored["broken_link_flags"]
    assert infy_scored["dimensions"]["garp_valuation"]["score"] == 3

    # HDFC Bank-style large-scale bank with post-merger ROE 11% (Ro=1) and 1L+ Cr CFO -> Stage 1 Qualified (not collapsed to Stage 0)
    hdfc = derive_company_payload_from_metrics({
        "isin": "INE040A01034", "name": "HDFC Bank Ltd.", "sector": "Banking & Finance",
        "archetype": "financial_nbcf_markets",
        "rev_growth_yoy_pct": 5.2, "pat_growth_yoy_pct": 4.7,
        "roe_pct": 11.0, "cfo_inr_cr": 111856.0, "pe_ratio": 19.2, "fwd_pe_ratio": 14.3,
    }, provenance="indexed")
    assert hdfc["company_stage"] == 1

    # L&T-style infra EPC with +15.8% rev, CFO/EBITDA=0.46, +11,932 Cr FCF, 14.55% ROCE -> Stage 2 Repeating
    lt = derive_company_payload_from_metrics({
        "isin": "INE018A01030", "name": "Larsen & Toubro Ltd.", "sector": "Infrastructure",
        "archetype": "infra_epc_psu",
        "rev_growth_yoy_pct": 15.8, "ebitda_growth_yoy_pct": 8.0,
        "roce_pct": 14.55, "cfo_inr_cr": 16741.0, "ebitda_inr_cr": 36334.0, "fcf_inr_cr": 11932.0,
        "wc_days": 0.7, "ltm_ev_ebitda": 18.4,
    }, provenance="indexed")
    assert lt["dimensions"]["cash_conversion"]["score"] == 2
    assert lt["company_stage"] == 1  # E=1 keeps it Qualified (Stage 1), no longer false Stage 0
    assert "value_trap_risk" not in lt["broken_link_flags"]
