"""
Macro/Policy Risk -> Company Fundamental Vulnerability Transmission.
Pure Python, zero DB or web imports.

Tests extracted ``PolicyClaim`` risks and macro regime headwinds directly against a
company's balance sheet, profitability, capex cycle, and valuation ratios
(P/E, PEG, D/E, Net Debt/EBITDA, Interest Coverage, EBITDA Margin, Capex/CFO, WC days).
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

from indian_portfolio_agent.analysis.company_scorecard import normalize_financial_ratios
from indian_portfolio_agent.analysis.macro_regime import MacroRegimeAssessment
from indian_portfolio_agent.analysis.policy_claims import PolicyClaim
from indian_portfolio_agent.analysis.sub_sector_execution import SubSectorExecutionView
from indian_portfolio_agent.portfolio.sleeves import SectorView


def assess_company_risk_transmission(
    *,
    scorecard: Mapping[str, Any],
    macro_assess: MacroRegimeAssessment,
    sector_view: SectorView | None = None,
    sub_sector_view: SubSectorExecutionView | None = None,
    active_claims: Iterable[PolicyClaim] = (),
    value_chain_role: str = "all",
) -> dict[str, Any]:
    """Evaluate macro & policy-risk transmission onto one company's financial ratios."""
    arch = str(scorecard.get("archetype") or "complex_mfg_pharma")
    sector = str(scorecard.get("sector") or (sector_view.sector if sector_view else ""))
    sub_sector = str(
        scorecard.get("sub_sector")
        or (sub_sector_view.sub_sector if sub_sector_view else "")
    )
    exp = scorecard.get("macro_exposure") or {}
    clusters = {str(c).lower() for c in (exp.get("macro_clusters") or [])}

    raw_source = scorecard.get("financial_ratios") or scorecard.get("raw_metrics") or {}
    ratios = normalize_financial_ratios(raw_source)
    raw_metrics = scorecard.get("raw_metrics") or {}
    gnpa = raw_metrics.get("gnpa_pct") if isinstance(raw_metrics, Mapping) else None

    role = (value_chain_role or "all").strip().lower()
    scoped_risks = [
        c for c in active_claims
        if (not sector or c.sector == sector)
        and c.value_chain_role in {"all", role}
        and c.direction in {"headwind", "mixed"}
    ]
    sub_defined_risks = list(sub_sector_view.defined_policy_risks) if sub_sector_view else []
    mechanisms = {c.mechanism for c in scoped_risks} | {str(r.get("mechanism") or "") for r in sub_defined_risks}
    risk_clusters = set(clusters)
    for c in scoped_risks:
        risk_clusters.update(c.affected_clusters)
    for r in sub_defined_risks:
        risk_clusters.update(str(x).lower() for x in (r.get("clusters") or []))

    pe = ratios.get("pe_ratio")
    peg = ratios.get("peg_ratio")
    ev_eb = ratios.get("ltm_ev_ebitda")
    dte = ratios.get("debt_to_equity")
    nd_eb = ratios.get("net_debt_to_ebitda")
    ic = ratios.get("interest_coverage")
    eb_m = ratios.get("ebitda_margin_pct")
    eb_delta = ratios.get("ebitda_margin_delta_bps")
    roce = ratios.get("roce_pct")
    roe = ratios.get("roe_pct")
    cfo = ratios.get("cfo_inr_cr")
    capex_cfo = ratios.get("capex_to_cfo_ratio")
    capex_rev = ratios.get("capex_to_revenue_pct")
    wc_days = ratios.get("wc_days")

    triggered: list[dict[str, str]] = []

    # 1. Rate / Credit Risk vs Leverage & Interest Coverage
    rate_pressure = (
        "rbi_credit_rates" in mechanisms
        or "rate_credit" in risk_clusters
        or macro_assess.rates_carry_regime in {"TIGHT_NARROW_CARRY", "TIGHT_CARRY", "STRESS", "HAWKISH"}
    )
    if arch != "financial_nbcf_markets":
        breaches = []
        if dte is not None and dte > 0.8:
            breaches.append(f"D/E {dte:.2f}x")
        if nd_eb is not None and nd_eb > 2.5:
            breaches.append(f"Net Debt/EBITDA {nd_eb:.2f}x")
        if ic is not None and ic < 3.0:
            breaches.append(f"Interest coverage {ic:.2f}x")
        if breaches and rate_pressure:
            sev = "HIGH" if ((dte is not None and dte > 1.2) or (ic is not None and ic < 2.0)) else "MODERATE"
            triggered.append({
                "risk_code": "rate_leverage_risk",
                "severity": sev,
                "policy_driver": "Tight rates / RBI credit sensitivity",
                "metric_breach": ", ".join(breaches),
            })
    elif rate_pressure:
        fin_breaches = []
        if isinstance(gnpa, (int, float)) and float(gnpa) > 2.5:
            fin_breaches.append(f"GNPA {float(gnpa):.2f}%")
        if roe is not None and roe < 12.0:
            fin_breaches.append(f"ROE {roe:.1f}%")
        if fin_breaches:
            triggered.append({
                "risk_code": "rate_credit_quality_risk",
                "severity": "HIGH" if len(fin_breaches) > 1 else "MODERATE",
                "policy_driver": "RBI credit / liquidity tightening risk",
                "metric_breach": ", ".join(fin_breaches),
            })

    # 2. China Supply Dumping / Trade Pressure vs Margins & ROCE
    china_pressure = (
        macro_assess.china_supply_commodity == "DUMPING_HEADWIND"
        or "china_supply" in risk_clusters
        or "import_tariff_qco" in mechanisms
    )
    if china_pressure and "china_supply" in clusters:
        margin_breaches = []
        if eb_delta is not None and eb_delta <= -200:
            margin_breaches.append(f"EBITDA margin {eb_delta:+.0f} bps YoY")
        if eb_m is not None and eb_m < 12.0:
            margin_breaches.append(f"EBITDA margin {eb_m:.1f}%")
        if roce is not None and roce < 12.0 and arch != "financial_nbcf_markets":
            margin_breaches.append(f"ROCE {roce:.1f}%")
        if margin_breaches:
            triggered.append({
                "risk_code": "margin_dumping_risk",
                "severity": "HIGH" if len(margin_breaches) >= 2 else "MODERATE",
                "policy_driver": "China PPI dumping / import pricing pressure",
                "metric_breach": ", ".join(margin_breaches),
            })

    # 3. Govt Capex / Heavy Investment Cycle vs CFO & Working Capital
    capex_heavy = (
        "govt_capex" in clusters
        or "capex_outlay" in mechanisms
        or (capex_rev is not None and capex_rev >= 10.0)
    )
    if capex_heavy and arch != "financial_nbcf_markets":
        cash_strain = (
            (capex_cfo is not None and capex_cfo > 1.2)
            or (cfo is not None and cfo < 0)
        )
        wc_stretch = wc_days is not None and wc_days > 140.0
        if cash_strain and wc_stretch:
            triggered.append({
                "risk_code": "capex_working_capital_lag",
                "severity": "HIGH",
                "policy_driver": "Capex / public-project cash conversion lag",
                "metric_breach": f"WC {wc_days:.0f}d, Capex/CFO {capex_cfo if capex_cfo is not None else 'neg CFO'}",
            })

    # 4. Regulatory / Execution Friction vs Rich Multiples (P/E, EV/EBITDA, PEG)
    reg_or_lag = (
        "regulatory_price_control" in mechanisms
        or "gst_taxation" in mechanisms
        or (sector_view is not None and sector_view.axis_regime == "HEADWIND")
        or (sub_sector_view is not None and sub_sector_view.execution_verdict == "PROMISE_EXECUTION_LAG")
    )
    val_breaches = []
    if pe is not None and pe > 40.0:
        val_breaches.append(f"P/E {pe:.1f}x")
    if ev_eb is not None and ev_eb > 30.0:
        val_breaches.append(f"EV/EBITDA {ev_eb:.1f}x")
    if peg is not None and peg > 2.5:
        val_breaches.append(f"PEG {peg:.2f}x")
    if reg_or_lag and val_breaches:
        triggered.append({
            "risk_code": "multiple_derating_risk",
            "severity": "HIGH" if ((pe or 0) > 55.0 or (ev_eb or 0) > 40.0) else "MODERATE",
            "policy_driver": "Regulatory overhang or policy-promise lag vs valuation",
            "metric_breach": ", ".join(val_breaches),
        })

    # Clean compact ratio summary sorted for UI / diagnostic inspection
    ratio_keys = (
        "pe_ratio",
        "fwd_pe_ratio",
        "peg_ratio",
        "ltm_ev_ebitda",
        "debt_to_equity",
        "net_debt_to_ebitda",
        "interest_coverage",
        "ebitda_margin_pct",
        "ebitda_margin_delta_bps",
        "capex_to_revenue_pct",
        "capex_to_cfo_ratio",
        "roce_pct",
        "roe_pct",
        "wc_days",
        "rev_growth_yoy_pct",
    )
    compact_ratios = {k: ratios[k] for k in ratio_keys if k in ratios}

    if triggered:
        top_desc = "; ".join(f"{t['risk_code']} ({t['metric_breach']})" for t in triggered[:2])
        summary_line = f"{len(triggered)} policy/macro transmission risk(s): {top_desc}"
    else:
        summary_line = "No policy-driven financial stress triggers breached across tracked leverage/margin/valuation ratios."

    return {
        "sub_sector": sub_sector,
        "sub_sector_verdict": sub_sector_view.execution_verdict if sub_sector_view else None,
        "top_down_score": sub_sector_view.top_down_score if sub_sector_view else None,
        "bottom_up_execution": sub_sector_view.bottom_up_execution if sub_sector_view else None,
        "defined_policy_risk_count": len(scoped_risks) or len(sub_defined_risks),
        "company_ratios": compact_ratios,
        "triggered_risks": triggered,
        "summary": summary_line,
    }
