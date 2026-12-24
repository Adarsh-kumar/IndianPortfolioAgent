"""
Top-down India + US + China macro-economic regime assessment. Pure Python, no I/O.

Quantitative indicators carry explicit provenance (``indexed`` vs ``web``) and an
``as_of`` date so live runs can blend web-fetched figures with future local time
series, while backtests can require ``indexed`` data only. Code derives the four
regime labels deterministically from the numbers.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

ProvenanceType = Literal["indexed", "web"]

# Proposed starting thresholds for regime classification (tunable constants).
US_10Y_HIGH_PCT = 4.5
NARROW_CARRY_SPREAD_BPS = 200.0
POLICY_CARRY_MIN_BPS = 125.0
INDIA_CPI_TARGET_PCT = 4.0
INDIA_CPI_UPPER_BAND_PCT = 6.0

US_HY_RISK_OFF_BPS = 450.0
INR_WEAKENING_YOY_PCT = 3.5
DXY_STRONG_LEVEL = 106.0

INDIA_CREDIT_SLOW_PCT = 10.5
INDIA_CREDIT_FAST_PCT = 14.0
PMI_EXPANSION_STRONG = 54.0
PMI_SLOWDOWN = 50.0

BRENT_HIGH_USD = 85.0
CHINA_PPI_DEFLATION_PCT = -1.0
USD_CNY_WEAK_LEVEL = 7.25


@dataclass(frozen=True)
class IndicatorPoint:
    """Single macro indicator observation with provenance."""

    value: float
    as_of: str = ""
    provenance: ProvenanceType = "web"
    source_ref: str = ""


@dataclass(frozen=True)
class GlobalMacroSnapshot:
    """Normalized quantitative macro indicators across India, the US, and China."""

    as_of_date: str
    # Rates & Carry
    us_10y_yield_pct: IndicatorPoint | None = None
    in_10y_yield_pct: IndicatorPoint | None = None
    fed_funds_rate_pct: IndicatorPoint | None = None
    rbi_repo_rate_pct: IndicatorPoint | None = None
    india_cpi_yoy_pct: IndicatorPoint | None = None
    # Liquidity, FX & Flows
    dxy_index: IndicatorPoint | None = None
    usd_inr: IndicatorPoint | None = None
    usd_inr_yoy_pct: IndicatorPoint | None = None
    us_hy_oas_bps: IndicatorPoint | None = None
    net_fpi_equity_90d_inr_cr: IndicatorPoint | None = None
    # Domestic Growth & Credit
    india_credit_growth_yoy_pct: IndicatorPoint | None = None
    india_mfg_pmi: IndicatorPoint | None = None
    union_capex_ytd_yoy_pct: IndicatorPoint | None = None
    # External: China & Commodities
    brent_crude_usd: IndicatorPoint | None = None
    china_ppi_yoy_pct: IndicatorPoint | None = None
    usd_cny: IndicatorPoint | None = None
    us_ism_mfg_pmi: IndicatorPoint | None = None
    # Narrative policy bullets collected alongside indicators
    india_policy_notes: tuple[str, ...] = ()
    us_policy_notes: tuple[str, ...] = ()
    china_policy_notes: tuple[str, ...] = ()


@dataclass(frozen=True)
class MacroRegimeAssessment:
    """Deterministic top-down regime derived from ``GlobalMacroSnapshot``."""

    as_of_date: str
    in_us_10y_spread_bps: float | None
    rates_carry_regime: str  # EASING | NEUTRAL | TIGHT_NARROW_CARRY
    liquidity_flow_regime: str  # RISK_ON | NEUTRAL | RISK_OFF
    domestic_growth_credit: str  # ACCELERATING | STEADY | SLOWING
    china_supply_commodity: str  # BENIGN | DUMPING_HEADWIND | INPUT_INFLATION
    alerts: tuple[str, ...] = field(default_factory=tuple)
    provenance_counts: dict[str, int] = field(default_factory=dict)


def _val(pt: IndicatorPoint | None) -> float | None:
    return pt.value if pt is not None else None


def _point_from_raw(raw: Any) -> IndicatorPoint | None:
    if raw is None:
        return None
    if isinstance(raw, IndicatorPoint):
        return raw
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        return IndicatorPoint(value=float(raw))
    if isinstance(raw, dict):
        v = raw.get("value")
        if isinstance(v, bool) or v is None:
            return None
        try:
            num = float(v)
        except (TypeError, ValueError):
            return None
        prov = str(raw.get("provenance") or "web").lower()
        provenance: ProvenanceType = "indexed" if prov == "indexed" else "web"
        return IndicatorPoint(
            value=num,
            as_of=str(raw.get("as_of") or ""),
            provenance=provenance,
            source_ref=str(raw.get("source_ref") or ""),
        )
    return None


def snapshot_from_dict(raw: dict[str, Any]) -> GlobalMacroSnapshot:
    """Build a ``GlobalMacroSnapshot`` safely from a JSON/dict payload."""
    fields = (
        "us_10y_yield_pct", "in_10y_yield_pct", "fed_funds_rate_pct",
        "rbi_repo_rate_pct", "india_cpi_yoy_pct", "dxy_index", "usd_inr",
        "usd_inr_yoy_pct", "us_hy_oas_bps", "net_fpi_equity_90d_inr_cr",
        "india_credit_growth_yoy_pct", "india_mfg_pmi", "union_capex_ytd_yoy_pct",
        "brent_crude_usd", "china_ppi_yoy_pct", "usd_cny", "us_ism_mfg_pmi",
    )
    kwargs: dict[str, Any] = {"as_of_date": str(raw.get("as_of_date") or "")}
    for name in fields:
        kwargs[name] = _point_from_raw(raw.get(name))
    for note_key in ("india_policy_notes", "us_policy_notes", "china_policy_notes"):
        items = raw.get(note_key)
        kwargs[note_key] = tuple(str(x) for x in items) if isinstance(items, (list, tuple)) else ()
    return GlobalMacroSnapshot(**kwargs)


def assess_macro_regime(snap: GlobalMacroSnapshot) -> MacroRegimeAssessment:
    """Compute deterministic India + US + China macro regime flags and alerts."""
    alerts: list[str] = []

    us10 = _val(snap.us_10y_yield_pct)
    in10 = _val(snap.in_10y_yield_pct)
    spread_bps = round((in10 - us10) * 100, 1) if (us10 is not None and in10 is not None) else None
    cpi = _val(snap.india_cpi_yoy_pct)

    # 1. Rates & Carry
    rbi_repo = _val(snap.rbi_repo_rate_pct)
    fed_funds = _val(snap.fed_funds_rate_pct)
    policy_carry_bps = (
        round((rbi_repo - fed_funds) * 100, 1)
        if (rbi_repo is not None and fed_funds is not None)
        else None
    )
    india_real_repo = (
        round(rbi_repo - cpi, 2)
        if (rbi_repo is not None and cpi is not None)
        else None
    )

    narrow_carry = spread_bps is not None and spread_bps < NARROW_CARRY_SPREAD_BPS
    narrow_policy_carry = policy_carry_bps is not None and policy_carry_bps < POLICY_CARRY_MIN_BPS
    negative_real_rate = india_real_repo is not None and india_real_repo < 0.0
    high_us10 = us10 is not None and us10 >= US_10Y_HIGH_PCT
    high_cpi = cpi is not None and cpi >= INDIA_CPI_UPPER_BAND_PCT
    if narrow_carry:
        alerts.append(
            f"Narrow IN-US 10Y spread ({spread_bps:.0f} bps < {NARROW_CARRY_SPREAD_BPS:.0f} bps): "
            "constrains RBI easing and pressures FPI flows."
        )
    if narrow_policy_carry:
        alerts.append(
            f"Narrow RBI-Fed policy corridor ({policy_carry_bps:.0f} bps < {POLICY_CARRY_MIN_BPS:.0f} bps): "
            "limits India policy-rate cut room."
        )
    if negative_real_rate and high_cpi:
        alerts.append(
            f"India real policy rate negative ({india_real_repo:+.2f}%): RBI repo {rbi_repo:.2f}% trails CPI {cpi:.2f}%."
        )
    if high_us10:
        alerts.append(f"Elevated US 10Y yield ({us10:.2f}%): discount-rate headwind for high-multiple growth.")
    if high_cpi:
        alerts.append(f"India CPI ({cpi:.2f}%) near/above {INDIA_CPI_UPPER_BAND_PCT:.1f}% tolerance ceiling.")

    if narrow_carry or narrow_policy_carry or high_cpi or (high_us10 and (cpi is None or cpi > INDIA_CPI_TARGET_PCT)):
        rates_regime = "TIGHT_NARROW_CARRY"
    elif (
        (cpi is not None and cpi <= INDIA_CPI_TARGET_PCT + 0.5)
        and (spread_bps is None or spread_bps >= NARROW_CARRY_SPREAD_BPS + 50)
        and (policy_carry_bps is None or policy_carry_bps >= POLICY_CARRY_MIN_BPS)
        and not negative_real_rate
        and (us10 is None or us10 < US_10Y_HIGH_PCT)
    ):
        rates_regime = "EASING"
    else:
        rates_regime = "NEUTRAL"

    # 2. Liquidity & Global Risk Flows
    hy = _val(snap.us_hy_oas_bps)
    fpi = _val(snap.net_fpi_equity_90d_inr_cr)
    inr_yoy = _val(snap.usd_inr_yoy_pct)
    dxy = _val(snap.dxy_index)
    risk_off_signals = 0
    if hy is not None and hy >= US_HY_RISK_OFF_BPS:
        risk_off_signals += 1
        alerts.append(f"US HY spread widened ({hy:.0f} bps): global risk-off stress.")
    if fpi is not None and fpi < -15_000:
        risk_off_signals += 1
        alerts.append(f"90d net FPI equity outflow (₹{fpi:,.0f} cr): headwind for capital markets & large caps.")
    if inr_yoy is not None and inr_yoy >= INR_WEAKENING_YOY_PCT:
        risk_off_signals += 1
        alerts.append(f"INR depreciating ({inr_yoy:+.1f}% YoY): boosts exporters, drains domestic RBI liquidity.")
    if dxy is not None and dxy >= DXY_STRONG_LEVEL:
        risk_off_signals += 1
        alerts.append(f"Strong US Dollar (DXY {dxy:.1f} >= {DXY_STRONG_LEVEL:.0f}): global dollar squeeze pressure on EM flows.")

    if risk_off_signals >= 2 or (hy is not None and hy >= US_HY_RISK_OFF_BPS):
        liquidity_regime = "RISK_OFF"
    elif (fpi is not None and fpi > 10_000) and (hy is None or hy < 350) and (dxy is None or dxy < DXY_STRONG_LEVEL):
        liquidity_regime = "RISK_ON"
    else:
        liquidity_regime = "NEUTRAL"

    # 3. Domestic Growth & Credit
    credit = _val(snap.india_credit_growth_yoy_pct)
    pmi = _val(snap.india_mfg_pmi)
    capex = _val(snap.union_capex_ytd_yoy_pct)
    if (credit is not None and credit < INDIA_CREDIT_SLOW_PCT) or (pmi is not None and pmi < PMI_SLOWDOWN):
        growth_regime = "SLOWING"
        alerts.append("Domestic credit or manufacturing PMI indicates slowing growth momentum.")
    elif (
        (credit is not None and credit >= INDIA_CREDIT_FAST_PCT)
        or (pmi is not None and pmi >= PMI_EXPANSION_STRONG and (capex is None or capex >= 10.0))
    ):
        growth_regime = "ACCELERATING"
    else:
        growth_regime = "STEADY"

    # 4. China Supply-Side & Global Commodities (evaluate alerts independently)
    brent = _val(snap.brent_crude_usd)
    china_ppi = _val(snap.china_ppi_yoy_pct)
    usd_cny = _val(snap.usd_cny)
    cny_dumping_stress = usd_cny is not None and usd_cny >= USD_CNY_WEAK_LEVEL and (china_ppi is None or china_ppi < 1.0)
    china_deflating = china_ppi is not None and china_ppi <= CHINA_PPI_DEFLATION_PCT

    if brent is not None and brent >= BRENT_HIGH_USD:
        alerts.append(f"Brent crude elevated (${brent:.1f}/bbl): CAD and margin pressure.")
    if china_deflating:
        alerts.append(
            f"China PPI deflation ({china_ppi:+.1f}% YoY): overcapacity dumping risk for chemicals, steel & solar."
        )
    elif cny_dumping_stress:
        alerts.append(f"Weak Yuan (USD/CNY {usd_cny:.2f}): export competitiveness & China dumping pressure.")

    if brent is not None and brent >= BRENT_HIGH_USD:
        china_comm_regime = "INPUT_INFLATION"
    elif china_deflating or cny_dumping_stress:
        china_comm_regime = "DUMPING_HEADWIND"
    else:
        china_comm_regime = "BENIGN"

    # Provenance summary across populated indicator fields
    prov_counts = {"indexed": 0, "web": 0}
    for attr in vars(snap).values():
        if isinstance(attr, IndicatorPoint):
            prov_counts[attr.provenance] += 1

    return MacroRegimeAssessment(
        as_of_date=snap.as_of_date,
        in_us_10y_spread_bps=spread_bps,
        rates_carry_regime=rates_regime,
        liquidity_flow_regime=liquidity_regime,
        domestic_growth_credit=growth_regime,
        china_supply_commodity=china_comm_regime,
        alerts=tuple(alerts),
        provenance_counts=prov_counts,
    )


def format_macro_brief_for_prompt(
    snap: GlobalMacroSnapshot,
    assessment: MacroRegimeAssessment,
) -> str:
    """Render a compact global macro block suitable for sector/company prompts."""
    lines = [
        f"=== GLOBAL MACRO BRIEF (India + US + China, as of {snap.as_of_date or 'latest'}) ===",
        f"Regimes: rates_carry={assessment.rates_carry_regime}, "
        f"liquidity_flow={assessment.liquidity_flow_regime}, "
        f"domestic_growth={assessment.domestic_growth_credit}, "
        f"china_commodity={assessment.china_supply_commodity}",
    ]
    if assessment.in_us_10y_spread_bps is not None:
        lines.append(f"IN-US 10Y Spread: {assessment.in_us_10y_spread_bps:.0f} bps")

    def add_pt(label: str, pt: IndicatorPoint | None, suffix: str = "") -> None:
        if pt is not None:
            tag = f"[{pt.provenance.upper()}]"
            lines.append(f"  - {label}: {pt.value:g}{suffix} {tag}")

    add_pt("US 10Y Yield", snap.us_10y_yield_pct, "%")
    add_pt("India 10Y G-Sec", snap.in_10y_yield_pct, "%")
    add_pt("Fed Funds Rate", snap.fed_funds_rate_pct, "%")
    add_pt("RBI Repo", snap.rbi_repo_rate_pct, "%")
    add_pt("India CPI YoY", snap.india_cpi_yoy_pct, "%")
    add_pt("US Dollar Index (DXY)", snap.dxy_index)
    add_pt("USD/INR Spot", snap.usd_inr, " INR")
    add_pt("USD/INR YoY", snap.usd_inr_yoy_pct, "%")
    add_pt("US HY OAS", snap.us_hy_oas_bps, " bps")
    add_pt("90d Net FPI Equity", snap.net_fpi_equity_90d_inr_cr, " Cr")
    add_pt("India Credit Growth", snap.india_credit_growth_yoy_pct, "%")
    add_pt("India Mfg PMI", snap.india_mfg_pmi)
    add_pt("Union Capex YTD YoY", snap.union_capex_ytd_yoy_pct, "%")
    add_pt("Brent Crude", snap.brent_crude_usd, " USD")
    add_pt("China PPI YoY", snap.china_ppi_yoy_pct, "%")
    add_pt("USD/CNY", snap.usd_cny)
    add_pt("US ISM Mfg PMI", snap.us_ism_mfg_pmi)

    if assessment.alerts:
        lines.append("Alerts:")
        for a in assessment.alerts:
            lines.append(f"  ! {a}")

    for title, notes in (
        ("India Policy Notes", snap.india_policy_notes),
        ("US Transmission Notes", snap.us_policy_notes),
        ("China Supply Notes", snap.china_policy_notes),
    ):
        if notes:
            lines.append(f"{title}: " + " | ".join(notes))

    return "\n".join(lines)
