from __future__ import annotations

import pandas as pd

from indian_portfolio_agent.acquire.sources.pilot_equity_feed import extract_metrics_from_yfinance_data
from indian_portfolio_agent.analysis.macro_regime import GlobalMacroSnapshot, IndicatorPoint, assess_macro_regime
from indian_portfolio_agent.analysis.policy_claims import HousePolicyThesis, PolicyClaim
from indian_portfolio_agent.analysis.risk_transmission import assess_company_risk_transmission
from indian_portfolio_agent.analysis.sub_sector_execution import derive_sub_sector_execution_views
from indian_portfolio_agent.api.schemas import DiagnoseHoldingIn, DiagnoseRequest
from indian_portfolio_agent.portfolio.diagnostic_service import diagnose_portfolio
from indian_portfolio_agent.portfolio.grounding import derive_company_payload_from_metrics
from indian_portfolio_agent.portfolio.sleeves import SectorView
from indian_portfolio_agent.portfolio.snapshot_store import (
    DiagnosticSnapshotBundle,
    bundle_from_dict,
    bundle_to_dict,
    scorecards_to_company_views,
)


def test_yfinance_and_grounding_extract_debt_margin_capex_and_solvency_gates():
    inc = pd.DataFrame(
        {
            "2026-03-31": [2000e7, 240e7, 180e7, 90e7, 80e7],
            "2025-03-31": [1600e7, 288e7, 220e7, 40e7, 120e7],
        },
        index=["Total Revenue", "EBITDA", "EBIT", "Interest Expense", "Net Income"],
    )
    bs = pd.DataFrame(
        {
            "2026-03-31": [3000e7, 600e7, 1000e7, 1600e7, 100e7, 700e7, 200e7, 150e7],
        },
        index=[
            "Total Assets",
            "Current Liabilities",
            "Stockholders Equity",
            "Total Debt",
            "Cash And Cash Equivalents",
            "Accounts Receivable",
            "Inventory",
            "Accounts Payable",
        ],
    )
    cf = pd.DataFrame(
        {
            "2026-03-31": [160e7, -300e7],
        },
        index=["Operating Cash Flow", "Capital Expenditure"],
    )
    info = {"trailingPE": 48.0, "forwardPE": 38.0, "enterpriseToEbitda": 29.0, "returnOnEquity": 0.14}

    raw = extract_metrics_from_yfinance_data(
        isin="INE999X01001",
        symbol="LEVERCO",
        name="Levered Chem Ltd.",
        sector="Manufacturing",
        archetype="complex_mfg_pharma",
        info=info,
        income_stmt=inc,
        balance_sheet=bs,
        cashflow=cf,
        as_of_date="2026-12-21",
    )
    assert raw["debt_to_equity"] == 1.6
    assert raw["net_debt_to_ebitda"] == 6.25
    assert raw["interest_coverage"] == 2.0
    assert raw["ebitda_margin_pct"] == 12.0
    assert raw["ebitda_margin_delta_bps"] == -600.0
    assert raw["capex_to_revenue_pct"] == 15.0
    assert raw["capex_to_cfo_ratio"] == 1.88

    # High D/E + Net Debt/EBITDA + low Interest Coverage caps Stage & cap_pct and flags risks
    raw["qualification_score"] = 2
    raw["qualification_evidence"] = "ISO certified chemical plant"
    scored = derive_company_payload_from_metrics(raw)
    assert "leverage_stress" in scored["broken_link_flags"]
    assert "capex_cash_strain" in scored["broken_link_flags"]
    assert "margin_compression" in scored["broken_link_flags"]
    assert scored["company_stage"] <= 2
    assert scored["company_cap_pct"] <= 2.0
    assert scored["financial_ratios"]["debt_to_equity"] == 1.6


def test_sub_sector_execution_and_risk_transmission_end_to_end():
    macro_snap = GlobalMacroSnapshot(
        as_of_date="2026-12-21",
        rbi_repo_rate_pct=IndicatorPoint(6.5, "2026-12-18", "indexed", "rbi"),
        in_10y_yield_pct=IndicatorPoint(6.9, "2026-12-18", "indexed", "rbi"),
        us_10y_yield_pct=IndicatorPoint(4.2, "2026-12-18", "indexed", "fred"),
        union_capex_ytd_yoy_pct=IndicatorPoint(22.0, "2026-11-30", "indexed", "cga"),
        china_ppi_yoy_pct=IndicatorPoint(-2.8, "2026-11-15", "indexed", "china"),
        india_mfg_pmi=IndicatorPoint(56.5, "2026-12-01", "indexed", "pmi"),
        us_ism_mfg_pmi=IndicatorPoint(48.5, "2026-12-01", "indexed", "ism"),
    )
    macro_assess = assess_macro_regime(macro_snap)

    claims = [
        PolicyClaim(
            claim_id="sebi-curb-cm",
            doc_id="sebi:2026",
            source_type="sebi",
            published_date="2026-10-15",
            sector="Capital Markets",
            sub_theme="fno_lot_curbs",
            value_chain_role="domestic_platform",
            mechanism="regulatory_price_control",
            commitment_stage=2,
            direction="headwind",
            magnitude_note="Weekly expiry curbs",
            exact_quote="Rationalisation of index derivatives lot size",
            affected_clusters=("regulatory_sensitive",),
            time_horizon="cyclical_6_18m",
        ),
        PolicyClaim(
            claim_id="rbi-tight-credit",
            doc_id="rbi:2026",
            source_type="rbi",
            published_date="2026-11-20",
            sector="Manufacturing",
            sub_theme="working_capital_rates",
            value_chain_role="all",
            mechanism="rbi_credit_rates",
            commitment_stage=2,
            direction="headwind",
            magnitude_note="Tight liquidity corridor",
            exact_quote="Repo kept restrictive at 6.50%",
            affected_clusters=("rate_credit",),
            time_horizon="cyclical_6_18m",
        ),
        PolicyClaim(
            claim_id="rdss-transformer-outlay",
            doc_id="pib:2026:rdss",
            source_type="pib",
            published_date="2026-11-25",
            sector="Manufacturing",
            sub_theme="grid_equipment_capex",
            value_chain_role="upstream_producer",
            mechanism="capex_outlay",
            commitment_stage=3,
            direction="tailwind",
            magnitude_note="PowerGrid HVDC & transformer outlay awarded",
            exact_quote="Substantial HVDC and substation awards cleared under RDSS.",
            affected_clusters=("govt_capex",),
            time_horizon="medium_1_3y",
        ),
    ]
    theses = {
        "Manufacturing": HousePolicyThesis(
            sector="Manufacturing",
            structural_theme="SECULAR_TAILWIND",
            structural_score=50.0,
            thesis_name="Grid & China+1 Mfg",
            rationale="Domestic grid capex + specialty manufacturing.",
        ),
        "Capital Markets": HousePolicyThesis(
            sector="Capital Markets",
            structural_theme="SECULAR_TAILWIND",
            structural_score=70.0,
            thesis_name="Financialization",
            rationale="SIP compounding.",
        ),
    }
    master = {
        "INE117A01022": {
            "symbol": "ABB",
            "name": "ABB India Ltd.",
            "canonical_sector": "Manufacturing",
            "archetype": "complex_mfg_pharma",
            "sub_sector": "capital_goods_grid_power",
            "value_chain_role": "upstream_producer",
        },
        "INE769A01020": {
            "symbol": "AARTIIND",
            "name": "Aarti Industries Ltd.",
            "canonical_sector": "Manufacturing",
            "archetype": "complex_mfg_pharma",
            "sub_sector": "specialty_chemicals",
            "value_chain_role": "upstream_producer",
        },
        "INE118H01025": {
            "symbol": "BSE",
            "name": "BSE Limited",
            "canonical_sector": "Capital Markets",
            "archetype": "financial_nbcf_markets",
            "sub_sector": "exchanges_wealth_amc",
            "value_chain_role": "domestic_platform",
        },
    }

    abb_card = derive_company_payload_from_metrics({
        "isin": "INE117A01022", "name": "ABB India Ltd.", "sector": "Manufacturing",
        "archetype": "complex_mfg_pharma", "rev_growth_yoy_pct": 24.0, "ebitda_growth_yoy_pct": 28.0,
        "roce_pct": 29.0, "cfo_inr_cr": 1500.0, "ebitda_inr_cr": 1800.0, "fcf_inr_cr": 1300.0,
        "wc_days": 55.0, "ebitda_margin_pct": 18.5, "debt_to_equity": 0.05, "pe_ratio": 62.0,
        "ltm_ev_ebitda": 42.0, "qualification_score": 3, "qualification_evidence": "HV grid OEM qualified",
        "macro_clusters": ["govt_capex"],
    })
    abb_card["sub_sector"] = "capital_goods_grid_power"

    aarti_card = derive_company_payload_from_metrics({
        "isin": "INE769A01020", "name": "Aarti Industries Ltd.", "sector": "Manufacturing",
        "archetype": "complex_mfg_pharma", "rev_growth_yoy_pct": 5.0, "ebitda_growth_yoy_pct": -10.0,
        "pat_growth_yoy_pct": 4.0, "roce_pct": 8.5, "cfo_inr_cr": 300.0, "ebitda_inr_cr": 900.0,
        "capex_inr_cr": 600.0, "capex_to_revenue_pct": 12.0, "capex_to_cfo_ratio": 2.0,
        "wc_days": 165.0, "ebitda_margin_pct": 11.0, "ebitda_margin_delta_bps": -300.0,
        "debt_to_equity": 1.35, "net_debt_to_ebitda": 3.8, "interest_coverage": 2.1,
        "pe_ratio": 44.0, "ltm_ev_ebitda": 20.0, "qualification_score": 2,
        "qualification_evidence": "Multi-step chemical plants",
        "macro_clusters": ["china_supply", "govt_capex", "rate_credit"],
    })
    aarti_card["sub_sector"] = "specialty_chemicals"

    bse_card = derive_company_payload_from_metrics({
        "isin": "INE118H01025", "name": "BSE Limited", "sector": "Capital Markets",
        "archetype": "financial_nbcf_markets", "rev_growth_yoy_pct": 42.0, "pat_growth_yoy_pct": 50.0,
        "roe_pct": 28.0, "pe_ratio": 48.0, "ltm_ev_ebitda": 35.0,
        "qualification_score": 3, "qualification_evidence": "Exchange monopoly",
        "macro_clusters": ["regulatory_sensitive"],
    })
    bse_card["sub_sector"] = "exchanges_wealth_amc"

    scorecards = {"INE117A01022": abb_card, "INE769A01020": aarti_card, "INE118H01025": bse_card}

    sub_views = derive_sub_sector_execution_views(
        macro_snap=macro_snap,
        macro_assess=macro_assess,
        claims=claims,
        theses=theses,
        security_master=master,
        company_scorecards=scorecards,
        as_of_date="2026-12-21",
    )

    assert sub_views["capital_goods_grid_power"].execution_verdict == "ALIGNED_EXECUTION"
    assert sub_views["specialty_chemicals"].execution_verdict in {"STRESSED_BOTH", "PROMISE_EXECUTION_LAG"}
    assert sub_views["specialty_chemicals"].median_debt_to_equity == 1.35

    tx_aarti = assess_company_risk_transmission(
        scorecard=aarti_card,
        macro_assess=macro_assess,
        sector_view=SectorView("Manufacturing", 3, "HOLD", "MEDIUM", 3.0, axis_regime="HEADWIND"),
        sub_sector_view=sub_views["specialty_chemicals"],
        active_claims=claims,
        value_chain_role="upstream_producer",
    )
    codes = {r["risk_code"] for r in tx_aarti["triggered_risks"]}
    assert "rate_leverage_risk" in codes
    assert "margin_dumping_risk" in codes
    assert "capex_working_capital_lag" in codes
    assert "multiple_derating_risk" in codes

    # Bundle JSON round-trip & stateless diagnose_portfolio propagation
    sector_views = {
        "Manufacturing": SectorView("Manufacturing", 3, "BUY", "HIGH", 4.5, axis_regime="BALANCED"),
        "Capital Markets": SectorView("Capital Markets", 4, "BUY", "HIGH", 4.5, axis_regime="BALANCED"),
    }
    bundle = DiagnosticSnapshotBundle(
        snapshot_version="2026-12-21T00:00:00Z",
        ruleset_version="0.2.0",
        macro_snapshot=macro_snap,
        macro_assessment=macro_assess,
        security_master=master,
        sector_views=sector_views,
        company_scorecards=scorecards,
        company_views=scorecards_to_company_views(scorecards),
        sub_sector_execution=sub_views,
        active_policy_claims=tuple(claims),
    )
    rehydrated = bundle_from_dict(bundle_to_dict(bundle))
    assert "capital_goods_grid_power" in rehydrated.sub_sector_execution
    assert len(rehydrated.active_policy_claims) == 3

    resp = diagnose_portfolio(
        rehydrated,
        DiagnoseRequest(
            risk_band="medium",
            holdings=[
                DiagnoseHoldingIn(isin="INE769A01020", name="AARTI INDUSTRIES LTD", buy_value=177_000, current_value=159_000),
                DiagnoseHoldingIn(isin="INE118H01025", name="BSE LIMITED", buy_value=232_000, current_value=280_000),
            ],
        ),
    )
    by_isin = {h.isin: h for h in resp.holdings}
    assert by_isin["INE769A01020"].sub_sector == "specialty_chemicals"
    assert by_isin["INE769A01020"].financial_ratios["debt_to_equity"] == 1.35
    assert any(r["risk_code"] == "rate_leverage_risk" for r in by_isin["INE769A01020"].policy_risk_impacts)
    assert by_isin["INE118H01025"].sub_sector == "exchanges_wealth_amc"
    assert by_isin["INE118H01025"].financial_ratios["pe_ratio"] == 48.0
    assert any(r["risk_code"] == "multiple_derating_risk" for r in by_isin["INE118H01025"].policy_risk_impacts)
