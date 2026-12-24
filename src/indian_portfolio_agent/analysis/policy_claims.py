"""
Dual-Horizon Subjective Policy & Developing-Economy Alignment Engine.
Pure Python core with optional YAML/JSON loaders.

Replaces opaque PDF-chunk RAG with typed, dated, verifiable ``PolicyClaim`` records
and curated ``HousePolicyThesis`` views separated across two horizons:
1. Structural Alignment (3-10y): developing-economy S-curves & multi-year reforms
2. Cyclical Macro/Policy (6-18m): US/China/India rates, FX, commodities, reg curbs
"""
from __future__ import annotations

import json
import math
from collections.abc import Iterable
from dataclasses import dataclass, replace
from datetime import date
from pathlib import Path
from typing import Any

from indian_portfolio_agent.analysis.sector_quant_pulse import SectorQuantPulse
from indian_portfolio_agent.analysis.survey_sentiment import SurveySectorSentiment
from indian_portfolio_agent.portfolio.sleeves import SectorView

VALUE_CHAIN_ROLES: tuple[str, ...] = (
    "all",
    "upstream_producer",
    "downstream_user",
    "exporter",
    "domestic_platform",
)

POLICY_MECHANISMS: tuple[str, ...] = (
    "capex_outlay",
    "pli_subsidy",
    "import_tariff_qco",
    "export_incentive_fta",
    "regulatory_price_control",
    "gst_taxation",
    "rbi_credit_rates",
    "structural_reform",
    "developing_economy_scurve",
)

COMMITMENT_WEIGHTS: dict[int, float] = {
    1: 0.25,  # Intent / discussion paper (NITI / committee note)
    2: 0.65,  # Enacted policy / Budget / final circular / ADD recommendation
    3: 0.90,  # Execution / disbursements / DAC AoN / contract award
    4: 1.00,  # Verified P&L / volume outcome
}

DIRECTIONS: tuple[str, ...] = ("tailwind", "headwind", "mixed", "neutral")
TIME_HORIZONS: tuple[str, ...] = ("cyclical_6_18m", "medium_1_3y", "structural_3_10y")
STRUCTURAL_THEMES: tuple[str, ...] = ("SECULAR_TAILWIND", "NEUTRAL", "STRUCTURAL_DRAG")

_DIR_SIGN: dict[str, float] = {
    "tailwind": 1.0,
    "headwind": -1.0,
    "mixed": 0.0,
    "neutral": 0.0,
}


@dataclass(frozen=True)
class PolicyClaim:
    """Single verifiable policy claim compiled from an official doc or research note."""

    claim_id: str
    doc_id: str
    source_type: str
    published_date: str
    sector: str
    sub_theme: str
    value_chain_role: str
    mechanism: str
    commitment_stage: int
    direction: str
    magnitude_note: str
    exact_quote: str
    affected_clusters: tuple[str, ...] = ()
    time_horizon: str = "medium_1_3y"
    valid_until: str = ""
    supersedes_claim_id: str = ""


@dataclass(frozen=True)
class HousePolicyThesis:
    """Curated multi-year developing-economy thesis for a sector."""

    sector: str
    structural_theme: str     # SECULAR_TAILWIND | NEUTRAL | STRUCTURAL_DRAG
    structural_score: float   # -100..+100
    thesis_name: str
    rationale: str
    key_tailwinds: tuple[str, ...] = ()
    key_risks: tuple[str, ...] = ()
    updated_at: str = ""
    owner: str = "house_desk"


def validate_policy_claim(raw: dict[str, Any]) -> PolicyClaim:
    """Validate and normalize a raw claim dictionary. Rejects uncited/undated claims."""
    pub = str(raw.get("published_date") or "").strip()
    if not pub:
        raise ValueError("PolicyClaim requires published_date (YYYY-MM-DD)")
    date.fromisoformat(pub)

    quote = str(raw.get("exact_quote") or "").strip()
    if not quote:
        raise ValueError("PolicyClaim requires non-empty exact_quote citation")

    sector = str(raw.get("sector") or "").strip()
    if not sector:
        raise ValueError("PolicyClaim requires sector")

    role = str(raw.get("value_chain_role") or "all").strip().lower()
    if role not in VALUE_CHAIN_ROLES:
        raise ValueError(f"Invalid value_chain_role: {role}")

    mech = str(raw.get("mechanism") or "").strip().lower()
    if mech not in POLICY_MECHANISMS:
        raise ValueError(f"Invalid mechanism: {mech}")

    stage = int(raw.get("commitment_stage", 1))
    if stage not in COMMITMENT_WEIGHTS:
        raise ValueError(f"Invalid commitment_stage: {stage} (expected 1..4)")

    direction = str(raw.get("direction") or "neutral").strip().lower()
    if direction not in DIRECTIONS:
        raise ValueError(f"Invalid direction: {direction}")

    horizon = str(raw.get("time_horizon") or "medium_1_3y").strip().lower()
    if horizon not in TIME_HORIZONS:
        raise ValueError(f"Invalid time_horizon: {horizon}")

    valid_until = str(raw.get("valid_until") or "").strip()
    if valid_until:
        date.fromisoformat(valid_until)

    clusters = tuple(
        str(c).strip().lower()
        for c in (raw.get("affected_clusters") or ())
        if str(c).strip()
    )

    return PolicyClaim(
        claim_id=str(raw.get("claim_id") or f"{raw.get('doc_id', 'doc')}:{sector}:{mech}").strip(),
        doc_id=str(raw.get("doc_id") or "").strip(),
        source_type=str(raw.get("source_type") or "official").strip().lower(),
        published_date=pub,
        sector=sector,
        sub_theme=str(raw.get("sub_theme") or "general").strip(),
        value_chain_role=role,
        mechanism=mech,
        commitment_stage=stage,
        direction=direction,
        magnitude_note=str(raw.get("magnitude_note") or "").strip(),
        exact_quote=quote,
        affected_clusters=clusters,
        time_horizon=horizon,
        valid_until=valid_until,
        supersedes_claim_id=str(raw.get("supersedes_claim_id") or "").strip(),
    )


def active_claims_as_of(claims: Iterable[PolicyClaim], as_of_date: str) -> list[PolicyClaim]:
    """Filter look-ahead/expired claims and retire superseded ones deterministically."""
    eligible: list[PolicyClaim] = []
    explicit_superseded: set[str] = set()

    for c in claims:
        if c.published_date > as_of_date:
            continue
        if c.valid_until and c.valid_until < as_of_date:
            continue
        eligible.append(c)
        if c.supersedes_claim_id:
            explicit_superseded.add(c.supersedes_claim_id)

    # Automatic supersession for identical (source_type, sector, sub_theme, role, mechanism)
    latest_by_slot: dict[tuple[str, str, str, str, str], PolicyClaim] = {}
    for c in sorted(eligible, key=lambda x: (x.published_date, x.claim_id)):
        if c.claim_id in explicit_superseded:
            continue
        slot = (c.source_type, c.sector, c.sub_theme.lower(), c.value_chain_role, c.mechanism)
        latest_by_slot[slot] = c

    return sorted(latest_by_slot.values(), key=lambda x: (x.sector, x.published_date))


def compute_claim_weight(claim: PolicyClaim, as_of_date: str) -> float:
    """Return commitment * recency-decay weight in [0, 1]."""
    base = COMMITMENT_WEIGHTS.get(claim.commitment_stage, 0.25)
    if claim.time_horizon == "structural_3_10y" and claim.commitment_stage >= 2:
        return base
    age_days = max(0, (date.fromisoformat(as_of_date) - date.fromisoformat(claim.published_date)).days)
    half_life = 270.0 if claim.commitment_stage == 1 else 720.0
    decay = math.exp(-math.log(2.0) * (age_days / half_life))
    return round(base * decay, 4)


def score_sector_policy(
    sector: str,
    claims: Iterable[PolicyClaim],
    house_thesis: HousePolicyThesis | None,
    cyclical_view: SectorView,
    *,
    as_of_date: str,
    role_filter: str | None = None,
    survey_sentiment: SurveySectorSentiment | None = None,
    quant_pulse: SectorQuantPulse | None = None,
) -> SectorView:
    """Combine Economic Survey sentiment + claims + house thesis + cyclical view."""
    active = [
        c for c in active_claims_as_of(claims, as_of_date)
        if c.sector == sector and (role_filter is None or c.value_chain_role in {"all", role_filter})
    ]

    structural_claims = [c for c in active if c.time_horizon in {"structural_3_10y", "medium_1_3y"}]
    cyclical_claims = [c for c in active if c.time_horizon == "cyclical_6_18m"]

    # Structural score [-100, +100] from house thesis, Survey sentiment & structural claims
    claim_struct = 0.0
    if structural_claims:
        num = sum(_DIR_SIGN[c.direction] * compute_claim_weight(c, as_of_date) for c in structural_claims)
        den = sum(compute_claim_weight(c, as_of_date) for c in structural_claims) or 1.0
        claim_struct = (num / den) * 100.0

    s_score = survey_sentiment.sentiment_score if survey_sentiment is not None else None
    if house_thesis is not None and s_score is not None and structural_claims:
        struct_score = round(0.40 * house_thesis.structural_score + 0.35 * s_score + 0.25 * claim_struct, 1)
    elif house_thesis is not None and s_score is not None:
        struct_score = round(0.55 * house_thesis.structural_score + 0.45 * s_score, 1)
    elif house_thesis is not None and structural_claims:
        struct_score = round(0.60 * house_thesis.structural_score + 0.40 * claim_struct, 1)
    elif s_score is not None and structural_claims:
        struct_score = round(0.50 * s_score + 0.50 * claim_struct, 1)
    elif house_thesis is not None:
        struct_score = round(float(house_thesis.structural_score), 1)
    elif s_score is not None:
        struct_score = round(float(s_score), 1)
    elif structural_claims:
        struct_score = round(claim_struct, 1)
    else:
        struct_score = 0.0

    struct_score = max(-100.0, min(100.0, struct_score))
    if house_thesis is not None and house_thesis.structural_theme in STRUCTURAL_THEMES and struct_score >= 25.0:
        struct_theme = house_thesis.structural_theme
    elif house_thesis is not None and house_thesis.structural_theme == "STRUCTURAL_DRAG":
        struct_theme = "STRUCTURAL_DRAG"
    elif struct_score >= 25.0:
        struct_theme = "SECULAR_TAILWIND"
    elif struct_score <= -25.0:
        struct_theme = "STRUCTURAL_DRAG"
    else:
        struct_theme = "NEUTRAL"

    # Cyclical adjustment from recent 6-18m official claims (plus enacted medium headwinds at 0.5x)
    cyc_score = float(cyclical_view.net_macro_score or 0.0)
    cyc_inputs: list[tuple[PolicyClaim, float]] = [(c, 1.0) for c in cyclical_claims] + [
        (c, 0.5) for c in active if c.time_horizon == "medium_1_3y" and c.direction == "headwind" and c.commitment_stage >= 2
    ]
    if cyc_inputs:
        c_num = sum(_DIR_SIGN[c.direction] * compute_claim_weight(c, as_of_date) * mult for c, mult in cyc_inputs)
        c_den = sum(compute_claim_weight(c, as_of_date) * mult for c, mult in cyc_inputs) or 1.0
        cyc_delta = (c_num / c_den) * 25.0
        cyc_score = round(max(-100.0, min(100.0, cyc_score + cyc_delta)), 1)

    if quant_pulse is not None:
        cyc_score = round(
            max(-100.0, min(100.0, cyc_score + 0.20 * quant_pulse.execution_pulse_score)),
            1,
        )

    if cyc_score >= 25.0:
        cyc_regime = "TAILWIND"
    elif cyc_score <= -25.0:
        cyc_regime = "HEADWIND"
    else:
        cyc_regime = "BALANCED" if (cyc_inputs or cyclical_view.net_macro_score is not None) else (cyclical_view.axis_regime or "BALANCED")

    # Symmetric upgrade & downgrade reconciliation:
    # Structural tailwinds upgrade HOLD->BUY only when cyclical score >= 0; active macro/policy
    # headwinds downgrade BUY/STRONG_BUY to HOLD/CAUTIOUS and tighten caps.
    stage = cyclical_view.stage if cyclical_view.stage is not None else 3
    rating = cyclical_view.rating or "HOLD"
    cap = cyclical_view.max_position_pct

    if cyc_regime == "HEADWIND" or cyc_score <= -20.0:
        if struct_theme == "STRUCTURAL_DRAG":
            rating = "CAUTIOUS"
            if cap is not None:
                cap = round(min(cap, 2.0), 2)
        else:
            if rating in {"STRONG_BUY", "BUY"}:
                rating = "HOLD"
            if cap is not None:
                cap = round(min(cap, 3.0 if struct_theme == "SECULAR_TAILWIND" else 2.25), 2)
    elif cyc_score < 0.0:
        if rating == "STRONG_BUY":
            rating = "BUY"
        elif rating == "BUY":
            rating = "HOLD"
        if cap is not None:
            cap = round(min(cap, 3.5), 2)
    elif struct_theme == "SECULAR_TAILWIND" and stage >= 3:
        if rating in {"HOLD", "CAUTIOUS"}:
            rating = "BUY"
        if cap is not None and cyc_regime != "TAILWIND":
            cap = min(cap, 4.5)
    elif struct_theme == "STRUCTURAL_DRAG":
        if rating == "BUY":
            rating = "HOLD"
        if cap is not None:
            cap = round(min(cap, 3.0), 2)

    # Hard quantitative divergence guard (MoSPI IIP / RBI Credit / NSDL FPI):
    # prevent premature BUY when official capital & output flows are diverging.
    if quant_pulse is not None and quant_pulse.pulse_label == "DIVERGING":
        if rating in {"STRONG_BUY", "BUY"}:
            rating = "HOLD"
        if cap is not None:
            cap = round(min(cap, 3.5), 2)

    citations: list[str] = []
    if house_thesis is not None:
        citations.append(f"[House Thesis: {house_thesis.thesis_name}]")
    if survey_sentiment is not None:
        citations.append(
            f"[EconSurvey {survey_sentiment.latest_year} | n={survey_sentiment.record_count}] "
            f"thrust={survey_sentiment.net_thrust_pct:+.0f}%, friction={survey_sentiment.friction_ratio:.2f}, "
            f"sentiment={survey_sentiment.sentiment_score:+.1f}"
        )
    if quant_pulse is not None and quant_pulse.citation:
        citations.append(quant_pulse.citation)
    for c in active[:3]:
        citations.append(f"[{c.source_type.upper()} {c.published_date}] {c.magnitude_note or c.exact_quote[:120]}")

    return replace(
        cyclical_view,
        rating=rating,
        axis_regime=cyc_regime,
        net_macro_score=cyc_score,
        max_position_pct=cap,
        structural_theme=struct_theme,
        structural_score=struct_score,
        policy_citations=tuple(citations),
    )


def load_house_policy_theses(path: Path | None) -> dict[str, HousePolicyThesis]:
    """Load curated sector structural theses from YAML or JSON."""
    if path is None or not path.is_file():
        return {}
    raw_text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        parsed = json.loads(raw_text)
    else:
        import yaml
        parsed = yaml.safe_load(raw_text)
    entries = parsed.get("theses", parsed) if isinstance(parsed, dict) else parsed
    if not isinstance(entries, list):
        return {}

    out: dict[str, HousePolicyThesis] = {}
    for item in entries:
        if not isinstance(item, dict) or not item.get("sector"):
            continue
        sec = str(item["sector"]).strip()
        theme = str(item.get("structural_theme") or "NEUTRAL").strip().upper()
        if theme not in STRUCTURAL_THEMES:
            theme = "NEUTRAL"
        out[sec] = HousePolicyThesis(
            sector=sec,
            structural_theme=theme,
            structural_score=float(item.get("structural_score", 0.0)),
            thesis_name=str(item.get("thesis_name") or sec).strip(),
            rationale=str(item.get("rationale") or "").strip(),
            key_tailwinds=tuple(str(x) for x in (item.get("key_tailwinds") or ())),
            key_risks=tuple(str(x) for x in (item.get("key_risks") or ())),
            updated_at=str(item.get("updated_at") or ""),
            owner=str(item.get("owner") or "house_desk"),
        )
    return out


def load_policy_claims(path: Path | None) -> list[PolicyClaim]:
    """Load typed policy claims from YAML or JSON."""
    if path is None or not path.is_file():
        return []
    raw_text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        parsed = json.loads(raw_text)
    else:
        import yaml
        parsed = yaml.safe_load(raw_text)
    items = parsed.get("claims", parsed) if isinstance(parsed, dict) else parsed
    if not isinstance(items, list):
        return []
    return [validate_policy_claim(x) for x in items if isinstance(x, dict)]
