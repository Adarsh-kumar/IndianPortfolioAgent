"""
Deterministic Macro x Sector Sensitivity Matrix. Pure Python, no I/O or DB.

Phase 1 Increment 1A (docs/b2b_macro_diagnostic_prd.md):
Converts daily 17-indicator US + India + China macro state into directional
axis scores (-2..+2), sector regimes (TAILWIND / BALANCED / HEADWIND), ratings,
and position caps across all 35 canonical sectors via ``analysis/axes.py``.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from indian_portfolio_agent.analysis.axes import assess_macro_axes
from indian_portfolio_agent.analysis.macro_regime import (
    GlobalMacroSnapshot,
    MacroRegimeAssessment,
)
from indian_portfolio_agent.analysis.survey_sentiment import SurveySectorSentiment
from indian_portfolio_agent.portfolio.sleeves import SectorView

_STAGE_CAP_PCT: dict[int, float] = {
    0: 0.0,
    1: 2.0,
    2: 3.0,
    3: 4.5,
    4: 6.0,
}


@dataclass(frozen=True)
class SectorSensitivity:
    """Directional sensitivities (-1..+1 weight multipliers) for a canonical sector."""

    china_dumping: float = 0.0     # -1.0 hurt by China deflation; +1.0 helped by cheap inputs
    us_demand: float = 0.0         # +1.0 helped by strong US ISM / exports
    brent_input: float = 0.0       # -1.0 hurt by high crude; +1.0 oil upstream beneficiary
    rate_easing: float = 0.0       # +1.0 helped by easing / strong domestic credit
    govt_capex: float = 0.0        # +1.0 helped by Union capex / strong domestic PMI
    reg_headwind: int = 0          # baseline structural regulatory score (-1, 0, +1)
    default_stage: int = 3         # baseline institutional/policy maturity stage (2..4)


_SECTOR_PROFILES: dict[str, SectorSensitivity] = {
    "Defence": SectorSensitivity(govt_capex=1.0, rate_easing=0.3, reg_headwind=1, default_stage=4),
    "Infrastructure": SectorSensitivity(govt_capex=1.0, rate_easing=0.6, reg_headwind=1, default_stage=4),
    "Water & Sanitation": SectorSensitivity(govt_capex=1.0, rate_easing=0.4, reg_headwind=1, default_stage=3),
    "Logistics & Transport": SectorSensitivity(govt_capex=0.8, brent_input=-0.7, rate_easing=0.3, default_stage=3),
    "Energy & Power": SectorSensitivity(govt_capex=0.8, china_dumping=-0.4, rate_easing=0.4, default_stage=4),
    "Telecom": SectorSensitivity(govt_capex=0.6, rate_easing=0.4, reg_headwind=0, default_stage=3),
    "Banking & Finance": SectorSensitivity(rate_easing=1.0, reg_headwind=0, default_stage=4),
    "Capital Markets": SectorSensitivity(rate_easing=0.9, reg_headwind=-1, default_stage=4),
    "Insurance": SectorSensitivity(rate_easing=0.7, reg_headwind=0, default_stage=3),
    "Housing & Real Estate": SectorSensitivity(rate_easing=1.0, govt_capex=0.4, default_stage=4),
    "Pharmaceuticals": SectorSensitivity(us_demand=0.7, china_dumping=-0.3, reg_headwind=0, default_stage=4),
    "Healthcare": SectorSensitivity(rate_easing=0.2, reg_headwind=0, default_stage=3),
    "Manufacturing": SectorSensitivity(china_dumping=-0.9, us_demand=0.5, govt_capex=0.5, brent_input=-0.4, default_stage=4),
    "Steel & Metals": SectorSensitivity(china_dumping=-1.0, govt_capex=0.7, default_stage=3),
    "Automotive": SectorSensitivity(china_dumping=-0.4, rate_easing=0.7, brent_input=-0.5, default_stage=4),
    "Digital & IT Services": SectorSensitivity(us_demand=1.0, default_stage=3),
    "Textiles & Apparel": SectorSensitivity(us_demand=0.8, china_dumping=-0.5, default_stage=3),
    "Consumer Goods": SectorSensitivity(rate_easing=0.5, brent_input=-0.5, china_dumping=0.3, default_stage=3),
    "Food Processing": SectorSensitivity(rate_easing=0.4, govt_capex=0.3, default_stage=3),
    "Media & Entertainment": SectorSensitivity(rate_easing=0.4, default_stage=3),
    "Tourism & Hospitality": SectorSensitivity(us_demand=0.4, rate_easing=0.4, brent_input=-0.4, default_stage=3),
    "Aviation": SectorSensitivity(brent_input=-1.0, rate_easing=0.3, default_stage=2),
    "Oil & Gas": SectorSensitivity(brent_input=0.8, reg_headwind=-1, default_stage=3),
    "Coal & Mining": SectorSensitivity(govt_capex=0.7, china_dumping=-0.5, default_stage=3),
    "Agriculture": SectorSensitivity(govt_capex=0.5, reg_headwind=0, default_stage=3),
    "Rural Development": SectorSensitivity(govt_capex=0.8, rate_easing=0.4, default_stage=3),
    "Urban Development": SectorSensitivity(govt_capex=0.9, rate_easing=0.6, default_stage=3),
    "MSME": SectorSensitivity(rate_easing=0.9, china_dumping=-0.5, default_stage=3),
    "Services (General)": SectorSensitivity(rate_easing=0.5, us_demand=0.3, default_stage=3),
    "Education & Skills": SectorSensitivity(govt_capex=0.5, default_stage=2),
    "Employment & Labour": SectorSensitivity(govt_capex=0.4, default_stage=2),
    "Environment & Climate": SectorSensitivity(govt_capex=0.8, china_dumping=-0.5, default_stage=3),
    "External Trade": SectorSensitivity(us_demand=0.7, china_dumping=-0.6, default_stage=3),
    "Social Welfare": SectorSensitivity(govt_capex=0.5, default_stage=2),
    "Macro Economy": SectorSensitivity(rate_easing=0.5, govt_capex=0.5, default_stage=3),
}


def _clamp_axis(val: float) -> int:
    return max(-2, min(2, int(round(val))))


def _macro_signals(snap: GlobalMacroSnapshot, assess: MacroRegimeAssessment) -> dict[str, float]:
    """Convert regime labels + raw indicators into normalized [-2, +2] macro drivers."""
    # China supply dumping (-1.5 deflationary shock, +0.5 benign, +0.75 reflation)
    # Computed independently of Brent oil so high oil never masks China PPI trends.
    china_ppi = snap.china_ppi_yoy_pct.value if snap.china_ppi_yoy_pct else None
    usd_cny = snap.usd_cny.value if snap.usd_cny else None
    if china_ppi is not None:
        if china_ppi <= -1.0 or (usd_cny is not None and usd_cny >= 7.25 and china_ppi < 1.0):
            china_sig = -1.5
        elif china_ppi >= 1.5:
            china_sig = 0.75
        else:
            china_sig = 0.5
    elif assess.china_supply_commodity == "DUMPING_HEADWIND":
        china_sig = -1.5
    elif assess.china_supply_commodity == "INPUT_INFLATION":
        china_sig = 0.0
    else:
        china_sig = 0.5

    # Crude oil shock (-1.5 high oil hurting importers, +0.5 low oil)
    brent = snap.brent_crude_usd.value if snap.brent_crude_usd else None
    if brent is not None:
        brent_sig = -1.5 if brent >= 85.0 else (0.5 if brent <= 72.0 else 0.0)
    elif assess.china_supply_commodity == "INPUT_INFLATION":
        brent_sig = -1.0
    else:
        brent_sig = 0.0

    # US / Export demand signal
    us_pmi = snap.us_ism_mfg_pmi.value if snap.us_ism_mfg_pmi else None
    inr_yoy = snap.usd_inr_yoy_pct.value if snap.usd_inr_yoy_pct else None
    us_sig = 0.0
    if us_pmi is not None:
        us_sig += 1.0 if us_pmi >= 52.0 else (-1.0 if us_pmi < 49.0 else 0.0)
    if assess.liquidity_flow_regime == "RISK_OFF":
        us_sig -= 0.5
    if inr_yoy is not None and inr_yoy >= 3.0:
        us_sig += 0.5  # milder FX tailwind for IT/Pharma exporters

    # Monetary & Credit signal
    if assess.rates_carry_regime == "EASING" and assess.domestic_growth_credit != "SLOWING":
        rate_sig = 1.5
    elif assess.rates_carry_regime == "TIGHT_NARROW_CARRY" or assess.liquidity_flow_regime == "RISK_OFF":
        rate_sig = -1.5 if assess.domestic_growth_credit == "SLOWING" else -1.0
    elif assess.domestic_growth_credit == "ACCELERATING":
        rate_sig = 1.0
    else:
        rate_sig = 0.0

    # Domestic Fiscal / Capex / Growth signal
    capex_yoy = snap.union_capex_ytd_yoy_pct.value if snap.union_capex_ytd_yoy_pct else None
    in_pmi = snap.india_mfg_pmi.value if snap.india_mfg_pmi else None
    fiscal_sig = 0.0
    if assess.domestic_growth_credit == "ACCELERATING":
        fiscal_sig = 1.5
    elif assess.domestic_growth_credit == "SLOWING":
        fiscal_sig = -1.0
    if capex_yoy is not None and capex_yoy >= 12.0:
        fiscal_sig = max(fiscal_sig, 1.5)
    elif in_pmi is not None and in_pmi >= 55.0:
        fiscal_sig = max(fiscal_sig, 1.0)

    return {
        "china_sig": china_sig,
        "brent_sig": brent_sig,
        "us_sig": max(-2.0, min(2.0, us_sig)),
        "rate_sig": rate_sig,
        "fiscal_sig": fiscal_sig,
    }


def _confidence_from_macro(snap: GlobalMacroSnapshot) -> str:
    present = sum(
        1
        for attr in (
            "us_10y_yield_pct", "in_10y_yield_pct", "fed_funds_rate_pct",
            "rbi_repo_rate_pct", "india_cpi_yoy_pct", "dxy_index", "usd_inr",
            "usd_inr_yoy_pct", "us_hy_oas_bps", "net_fpi_equity_90d_inr_cr",
            "india_credit_growth_yoy_pct", "india_mfg_pmi", "union_capex_ytd_yoy_pct",
            "brent_crude_usd", "china_ppi_yoy_pct", "usd_cny", "us_ism_mfg_pmi",
        )
        if getattr(snap, attr) is not None
    )
    if present >= 12:
        return "HIGH"
    if present >= 6:
        return "MEDIUM"
    return "LOW"


def derive_sector_view(
    sector: str,
    snap: GlobalMacroSnapshot,
    assess: MacroRegimeAssessment,
    *,
    survey_sentiment: SurveySectorSentiment | None = None,
) -> SectorView:
    """Derive a single canonical sector's deterministic 4-axis view and rating."""
    prof = _SECTOR_PROFILES.get(sector, SectorSensitivity(default_stage=3))
    sig = _macro_signals(snap, assess)

    china_contrib = (-prof.china_dumping * sig["china_sig"]) if prof.china_dumping >= 0 else (abs(prof.china_dumping) * sig["china_sig"])
    trade_score = _clamp_axis((prof.us_demand * sig["us_sig"]) + china_contrib)

    if survey_sentiment is not None:
        reg_score = _clamp_axis(0.5 * prof.reg_headwind + 1.0 * survey_sentiment.survey_reg_bias)
        reg_ev = (
            f"Survey(n={survey_sentiment.record_count}, thrust={survey_sentiment.net_thrust_pct:+.0f}%, "
            f"fric={survey_sentiment.friction_ratio:.2f}, curb={survey_sentiment.reg_curb_share:.2f})"
        )
    else:
        reg_score = _clamp_axis(prof.reg_headwind)
        reg_ev = f"Sector baseline policy posture ({prof.reg_headwind:+d})"

    brent_rate_contrib = (abs(prof.brent_input) * sig["brent_sig"]) if prof.brent_input < 0 else (prof.brent_input * (-sig["brent_sig"]))
    monetary_score = _clamp_axis((prof.rate_easing * sig["rate_sig"]) + 0.5 * brent_rate_contrib)

    fisc_survey = 0.5 * survey_sentiment.survey_fiscal_bias if survey_sentiment is not None else 0.0
    fiscal_score = _clamp_axis(
        (prof.govt_capex * sig["fiscal_sig"]) + (0.5 * prof.rate_easing * max(0.0, sig["rate_sig"])) + fisc_survey
    )

    raw_axes = {
        "trade_tariff": {
            "score": trade_score,
            "evidence": f"China={assess.china_supply_commodity}, Flow={assess.liquidity_flow_regime}",
        },
        "regulatory_pricing": {
            "score": reg_score,
            "evidence": reg_ev,
        },
        "monetary_credit": {
            "score": monetary_score,
            "evidence": f"Rates={assess.rates_carry_regime}, Growth={assess.domestic_growth_credit}",
        },
        "fiscal_demand": {
            "score": fiscal_score,
            "evidence": f"Growth/Credit={assess.domestic_growth_credit} (as of {assess.as_of_date})",
        },
    }
    assessed = assess_macro_axes(raw_axes)
    net_macro = float(assessed["net_macro_score"])
    axis_regime = str(assessed["axis_regime"])
    multiplier = float(assessed["axis_cap_multiplier"])
    stage = prof.default_stage

    # Calibrated rating bands: neutral/flat (0 to +14) stays HOLD rather than auto-BUY.
    if stage >= 4 and axis_regime == "TAILWIND" and net_macro >= 30.0:
        rating = "STRONG_BUY"
    elif stage >= 3 and axis_regime != "HEADWIND" and net_macro >= 15.0:
        rating = "BUY"
    elif axis_regime == "HEADWIND" or net_macro <= -20.0 or stage <= 1:
        rating = "CAUTIOUS"
    else:
        rating = "HOLD"

    base_cap = _STAGE_CAP_PCT.get(stage, 3.0)
    max_cap = round(base_cap * multiplier, 2)

    return SectorView(
        sector=sector,
        stage=stage,
        rating=rating,
        confidence=_confidence_from_macro(snap),
        max_position_pct=max_cap,
        run_id=f"macro-matrix:{assess.as_of_date}",
        axis_regime=axis_regime,
        net_macro_score=net_macro,
        headwind_axes=tuple(assessed["headwind_axes"]),
    )


def derive_sector_views(
    snap: GlobalMacroSnapshot,
    assess: MacroRegimeAssessment,
    *,
    sectors: Iterable[str] | None = None,
    overrides: dict[str, SectorView] | None = None,
    survey_sentiments: Mapping[str, SurveySectorSentiment] | None = None,
) -> dict[str, SectorView]:
    """Build deterministic ``SectorView`` table across all canonical sectors."""
    target_sectors = list(sectors) if sectors is not None else sorted(_SECTOR_PROFILES)
    s_map = survey_sentiments or {}
    out = {
        s: derive_sector_view(s, snap, assess, survey_sentiment=s_map.get(s))
        for s in target_sectors
    }
    if overrides:
        out.update(overrides)
    return out
