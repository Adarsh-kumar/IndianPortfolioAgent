"""
Company-level Learning-System, Execution, and GARP scorecard. Pure Python, no I/O.

Designed to separate genuine compounding businesses from two common traps:
1. Value traps (cheap trailing multiples paired with stagnant growth & stretched debtors).
2. Priced-for-perfection stories (65x+ EV/EBITDA or qualification without cash conversion).

Supports four business archetypes so non-manufacturing companies (financials,
infra/EPC PSUs, consumer platforms) are gated on the metrics that govern them
rather than failing a manufacturing OEM/FDA gate.
"""
from __future__ import annotations

from typing import Any

COMPANY_DIMENSIONS: tuple[str, ...] = (
    "execution_growth",
    "cash_conversion",
    "qualification",
    "repeatability",
    "garp_valuation",
    "roce_discipline",
)

COMPANY_WEIGHTS: dict[str, int] = {
    "execution_growth": 25,
    "cash_conversion": 20,
    "qualification": 15,
    "repeatability": 15,
    "garp_valuation": 15,
    "roce_discipline": 10,
}

ARCHETYPES: tuple[str, ...] = (
    "complex_mfg_pharma",
    "financial_nbcf_markets",
    "infra_epc_psu",
    "consumer_platform",
)
DEFAULT_ARCHETYPE = "complex_mfg_pharma"

_SECTOR_ARCHETYPE: dict[str, str] = {
    "Banking & Finance": "financial_nbcf_markets",
    "Capital Markets": "financial_nbcf_markets",
    "Insurance": "financial_nbcf_markets",
    "Defence": "infra_epc_psu",
    "Infrastructure": "infra_epc_psu",
    "Water & Sanitation": "infra_epc_psu",
    "Telecom": "infra_epc_psu",
    "Consumer Goods": "consumer_platform",
    "Media & Entertainment": "consumer_platform",
    "Digital & IT Services": "consumer_platform",
    "Textiles & Apparel": "consumer_platform",
    "Tourism & Hospitality": "consumer_platform",
    "Housing & Real Estate": "consumer_platform",
    "Food Processing": "consumer_platform",
    "Services (General)": "consumer_platform",
}

MAX_DIM_SCORE = 3
GATE_SCORE = 2

COMPANY_STAGE_NAMES: dict[int, str] = {
    0: "Unproven",
    1: "Qualified",
    2: "Repeating",
    3: "Executing",
    4: "GARP Compounder",
}

COMPANY_STAGE_CAP_PCT: dict[int, float] = {
    0: 0.0,
    1: 1.5,
    2: 2.5,
    3: 4.0,
    4: 6.0,
}

VALUATION_MULTIPLIER: dict[int, float] = {
    0: 0.67,
    1: 0.85,
    2: 1.0,
    3: 1.0,
}

DEFAULT_WEB_CONFIDENCE_FACTOR = 1.0

MACRO_CLUSTERS: tuple[str, ...] = (
    "china_supply",
    "us_export",
    "govt_capex",
    "rate_credit",
    "domestic_consumption",
    "regulatory_sensitive",
)


def normalize_archetype(raw: object) -> str:
    text = str(raw or "").strip().lower()
    return text if text in ARCHETYPES else DEFAULT_ARCHETYPE


def default_archetype_for_sector(sector: str) -> str:
    return _SECTOR_ARCHETYPE.get(sector, DEFAULT_ARCHETYPE)


def _score_dim(raw: Any) -> tuple[int, str, str | None]:
    """Return (score in 0..3, cited evidence text, note)."""
    if not isinstance(raw, dict):
        return 0, "", None
    value = raw.get("score")
    evidence = str(raw.get("evidence") or "").strip()
    if isinstance(value, bool):
        score = 0
    else:
        try:
            score = int(round(float(value)))
        except (TypeError, ValueError):
            score = 0
    score = max(0, min(MAX_DIM_SCORE, score))
    note = None
    if score >= GATE_SCORE and not evidence:
        score = 1
        note = "score capped at 1: no cited evidence"
    return score, evidence, note


def company_position_cap_pct(
    stage: int,
    garp_score: int,
    *,
    provenance: str = "indexed",
    web_confidence_factor: float = DEFAULT_WEB_CONFIDENCE_FACTOR,
) -> float:
    """Derive max single-stock weight (% of portfolio) from stage and valuation."""
    base = COMPANY_STAGE_CAP_PCT.get(stage, 0.0)
    val_mult = VALUATION_MULTIPLIER.get(garp_score, 0.85)
    prov_mult = web_confidence_factor if provenance == "web" else 1.0
    return round(base * val_mult * prov_mult, 2)


def normalize_macro_exposure(raw: Any) -> dict[str, Any]:
    """Normalise company-specific macro sensitivities and cluster tags."""
    block = raw if isinstance(raw, dict) else {}
    raw_clusters = block.get("macro_clusters")
    clusters = (
        sorted({str(c).strip().lower() for c in raw_clusters if str(c).strip().lower() in MACRO_CLUSTERS})
        if isinstance(raw_clusters, (list, tuple))
        else []
    )

    def _opt_float(val: Any) -> float | None:
        if isinstance(val, bool) or val is None:
            return None
        try:
            return round(float(val), 1)
        except (TypeError, ValueError):
            return None

    return {
        "export_revenue_pct": _opt_float(block.get("export_revenue_pct")),
        "china_input_dependence": str(block.get("china_input_dependence") or "unknown").lower(),
        "govt_capex_reliance": str(block.get("govt_capex_reliance") or "unknown").lower(),
        "rate_sensitive": bool(block.get("rate_sensitive", False)),
        "key_regulatory_overhang": str(block.get("key_regulatory_overhang") or "").strip(),
        "macro_clusters": clusters,
    }


def _stage_for_archetype(archetype: str, scores: dict[str, dict[str, Any]]) -> int:
    e = scores["execution_growth"]["score"]
    c = scores["cash_conversion"]["score"]
    q = scores["qualification"]["score"]
    r = scores["repeatability"]["score"]
    g = scores["garp_valuation"]["score"]
    ro = scores["roce_discipline"]["score"]

    if archetype == "financial_nbcf_markets":
        # Financials gate on franchise repeatability -> ROE -> growth + asset quality -> GARP
        if r < GATE_SCORE:
            return 0
        if ro < GATE_SCORE:
            return 1
        if e < GATE_SCORE or c < GATE_SCORE:
            return 2
        return 4 if g >= GATE_SCORE else 3

    if archetype in ("infra_epc_psu", "consumer_platform"):
        # EPC/PSU & consumer brands gate on order-book/brand repeatability -> growth -> cash + ROCE -> GARP
        if r < GATE_SCORE:
            return 0
        if e < GATE_SCORE:
            return 1
        if c < GATE_SCORE or ro < GATE_SCORE:
            return 2
        return 4 if g >= GATE_SCORE else 3

    # complex_mfg_pharma: strict qualification -> repeatability -> growth + cash -> ROCE + GARP
    if q < GATE_SCORE:
        return 0
    if r < GATE_SCORE:
        return 1
    if e < GATE_SCORE or c < GATE_SCORE:
        return 2
    return 4 if (ro >= GATE_SCORE and g >= GATE_SCORE) else 3


def _clean_ratio(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        num = float(val)
    except (TypeError, ValueError):
        return None
    return round(num, 2) if num == num and abs(num) != float("inf") else None


def normalize_financial_ratios(raw: Any) -> dict[str, float | None]:
    """Normalize valuation, leverage, margin, and capex ratios for audit & stress tests."""
    block = raw if isinstance(raw, dict) else {}
    keys = (
        "rev_growth_yoy_pct",
        "ebitda_growth_yoy_pct",
        "pat_growth_yoy_pct",
        "roce_pct",
        "roe_pct",
        "ebitda_margin_pct",
        "ebitda_margin_delta_bps",
        "pat_margin_pct",
        "debt_to_equity",
        "net_debt_to_ebitda",
        "interest_coverage",
        "cfo_inr_cr",
        "ebitda_inr_cr",
        "fcf_inr_cr",
        "capex_inr_cr",
        "capex_to_revenue_pct",
        "capex_to_cfo_ratio",
        "asset_turnover",
        "wc_days",
        "pe_ratio",
        "fwd_pe_ratio",
        "peg_ratio",
        "ltm_ev_ebitda",
        "fwd_ev_ebitda",
    )
    return {k: _clean_ratio(block.get(k)) for k in keys if _clean_ratio(block.get(k)) is not None}


def assess_company_scorecard(
    raw_dimensions: Any,
    *,
    archetype: str = DEFAULT_ARCHETYPE,
    provenance: str = "indexed",
    web_confidence_factor: float = DEFAULT_WEB_CONFIDENCE_FACTOR,
    financial_ratios: Any = None,
) -> dict[str, Any]:
    """Validate dimensions, apply anti-value-trap & solvency gates, and derive stage/cap."""
    arch = normalize_archetype(archetype)
    block = raw_dimensions if isinstance(raw_dimensions, dict) else {}
    notes: list[str] = []
    if not block:
        notes.append("no company dimensions provided")

    scores: dict[str, dict[str, Any]] = {}
    for dim in COMPANY_DIMENSIONS:
        score, text, note = _score_dim(block.get(dim))
        scores[dim] = {"score": score, "evidence": text}
        if note:
            notes.append(f"{dim}: {note}")

    # Anti-value-trap GARP rule: cheap trailing multiples cannot score high GARP
    # when active execution growth is weak/stagnant.
    e_score = scores["execution_growth"]["score"]
    g_score = scores["garp_valuation"]["score"]
    if e_score <= 1 and g_score > 1:
        scores["garp_valuation"]["score"] = 1
        notes.append("garp_valuation: capped at 1 because execution_growth <= 1 (anti-value-trap)")

    e = scores["execution_growth"]["score"]
    c = scores["cash_conversion"]["score"]
    q = scores["qualification"]["score"]
    r = scores["repeatability"]["score"]
    g = scores["garp_valuation"]["score"]
    ro = scores["roce_discipline"]["score"]

    stage = _stage_for_archetype(arch, scores)
    ratios = normalize_financial_ratios(financial_ratios)

    flags: list[str] = []
    if e <= 1 and (c <= 1 or ro <= 1):
        flags.append("value_trap_risk")
    moat_ok = q >= GATE_SCORE if arch == "complex_mfg_pharma" else r >= GATE_SCORE
    if moat_ok and c <= 1:
        flags.append("qual_without_cash")
    if g == 0:
        flags.append("priced_for_perfection")

    # Deterministic balance-sheet solvency, capex-strain, and margin-compression guards
    if arch != "financial_nbcf_markets" and ratios:
        dte = ratios.get("debt_to_equity")
        nd_ebitda = ratios.get("net_debt_to_ebitda")
        ic = ratios.get("interest_coverage")
        lev_reasons: list[str] = []
        if dte is not None and dte > 1.2:
            lev_reasons.append(f"D/E {dte:.2f}x > 1.2x")
        if nd_ebitda is not None and nd_ebitda > 3.5:
            lev_reasons.append(f"Net Debt/EBITDA {nd_ebitda:.2f}x > 3.5x")
        if ic is not None and ic < 2.5:
            lev_reasons.append(f"Interest coverage {ic:.2f}x < 2.5x")
        if lev_reasons:
            flags.append("leverage_stress")
            if stage > 2:
                stage = 2
            notes.append(f"solvency_cap: {', '.join(lev_reasons)} (stage capped at 2)")

        capex_cfo = ratios.get("capex_to_cfo_ratio")
        capex_cr = ratios.get("capex_inr_cr")
        cfo_cr = ratios.get("cfo_inr_cr")
        m_delta = ratios.get("ebitda_margin_delta_bps")
        heavy_capex = (capex_cfo is not None and capex_cfo > 1.5) or (
            capex_cr is not None and capex_cr > 0 and cfo_cr is not None and cfo_cr <= 0
        )
        if heavy_capex and m_delta is not None and m_delta < -150:
            flags.append("capex_cash_strain")
            notes.append("capex_cash_strain: heavy capex outpacing CFO while EBITDA margins contract")

        if m_delta is not None and m_delta <= -250:
            flags.append("margin_compression")
            notes.append(f"margin_compression: EBITDA margin contracted {abs(m_delta):.0f} bps YoY")

    weighted = sum(COMPANY_WEIGHTS[d] * scores[d]["score"] / MAX_DIM_SCORE for d in COMPANY_DIMENSIONS)
    prov = "web" if provenance == "web" else "indexed"
    cap = company_position_cap_pct(stage, g, provenance=prov, web_confidence_factor=web_confidence_factor)
    if "leverage_stress" in flags:
        cap = min(cap, 2.0)

    out = {
        "archetype": arch,
        "dimensions": scores,
        "company_stage": stage,
        "company_stage_name": COMPANY_STAGE_NAMES[stage],
        "learning_score": round(weighted, 1),
        "broken_link_flags": flags,
        "company_cap_pct": cap,
        "provenance": prov,
        "scorecard_notes": notes,
    }
    if ratios:
        out["financial_ratios"] = ratios
    return out


def apply_company_scorecard(
    result: dict[str, Any],
    *,
    archetype: str | None = None,
    provenance: str = "indexed",
    web_confidence_factor: float = DEFAULT_WEB_CONFIDENCE_FACTOR,
) -> dict[str, Any]:
    """Return a copy of a company analysis payload with deterministic scorecard fields."""
    arch = normalize_archetype(
        archetype or result.get("archetype") or default_archetype_for_sector(str(result.get("sector") or ""))
    )
    ratios_in = result.get("financial_ratios") or result.get("raw_metrics")
    assessed = assess_company_scorecard(
        result.get("dimensions"),
        archetype=arch,
        provenance=provenance,
        web_confidence_factor=web_confidence_factor,
        financial_ratios=ratios_in,
    )
    exposure = normalize_macro_exposure(result.get("macro_exposure"))
    return {**result, **assessed, "macro_exposure": exposure}
