"""
Multi-axis macro analysis and policy-lever classification. Pure functions, no I/O.

A single sector-wide execution stage misses *how* policy transmits to businesses:
two companies in the same sector can face opposite tariff, regulatory, or rate
exposure. This module models two deterministic layers:

1. Policy levers (on extracted records): classifies each policy record into a
   canonical lever (capex, PLI/subsidy, import tariffs/QCOs, export/FTA,
   regulation/price controls, GST/tax, RBI/credit, structural reform) with a
   keyword fallback for legacy records that predate lever extraction.

2. Macro axes (on sector analyses): the model reports cited evidence and a
   directional score (-2..+2) across four independent axes:
     - ``trade_tariff``        import dependence, BCD/QCOs, export tariffs/FTAs
     - ``regulatory_pricing``  licensing, SEBI/RBI/CERC/NPPA rules, price caps
     - ``monetary_credit``     rate sensitivity, liquidity, credit/risk weights
     - ``fiscal_demand``       budget capex/PLI, GST, domestic demand backdrop

   Code validates citations (uncited non-zero scores reset to 0), computes a
   weighted ``net_macro_score`` in [-100, +100], classifies the sector regime
   (TAILWIND / BALANCED / HEADWIND), and derives a conservative cap multiplier
   applied to the evidence-stage position cap.
"""
from __future__ import annotations

import re
from typing import Any

POLICY_LEVERS: tuple[str, ...] = (
    "capex_outlay",
    "pli_subsidy",
    "import_tariff_qco",
    "export_incentive_fta",
    "regulatory_price_control",
    "gst_taxation",
    "rbi_credit_rates",
    "structural_reform",
    "general",
)

LEVER_DIRECTIONS: tuple[str, ...] = ("tailwind", "headwind", "mixed", "neutral")

AXES: tuple[str, ...] = (
    "trade_tariff",
    "regulatory_pricing",
    "monetary_credit",
    "fiscal_demand",
)

MIN_AXIS_SCORE = -2
MAX_AXIS_SCORE = 2

# Weights for the [-100, +100] net macro score (sum to 100).
AXIS_WEIGHTS: dict[str, int] = {
    "trade_tariff": 25,
    "regulatory_pricing": 30,
    "monetary_credit": 20,
    "fiscal_demand": 25,
}

HEADWIND_THRESHOLD = -25.0
TAILWIND_THRESHOLD = 25.0

# Deterministic keyword rules for records extracted before policy_lever existed.
# Checked in priority order so specific trade/regulatory levers win over broad terms.
_LEVER_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "import_tariff_qco",
        re.compile(
            r"\b(import\s+dut(?:y|ies)|customs\s+dut(?:y|ies)|anti[-\s]?dumping|"
            r"safeguard\s+dut|qco|quality\s+control\s+order|import\s+dependen|"
            r"import\s+restriction|import\s+substitution|basic\s+customs|bcd|"
            r"indigenisation\s+list|positive\s+indigenisation)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "export_incentive_fta",
        re.compile(
            r"\b(rodtep|rosctl|export\s+dut|export\s+ban|export\s+incentive|"
            r"free\s+trade\s+agreement|\bfta\b|cbam|tariff\s+barrier|"
            r"merchandise\s+export|export\s+promotion|dgft)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "pli_subsidy",
        re.compile(
            r"\b(\bpli\b|production[-\s]+linked\s+incentive|subsid(?:y|ies)|"
            r"viability\s+gap|vgf|outlay\s+disburs|incentive\s+scheme|"
            r"interest\s+subvention|fame[-\s]*[ii12]*)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "rbi_credit_rates",
        re.compile(
            r"\b(\brbi\b|\bmpc\b|repo\s+rate|monetary\s+policy|liquidity|"
            r"risk\s+weight|ltv\s+ratio|credit\s+growth|\bnpa\b|capital\s+adequacy|"
            r"interest\s+rate|crr|slr)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "gst_taxation",
        re.compile(
            r"\b(\bgst\b|goods\s+and\s+services\s+tax|inverted\s+duty|"
            r"tax\s+rate|income\s+tax|corporate\s+tax|excise|cess|taxation)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "regulatory_price_control",
        re.compile(
            r"\b(\bsebi\b|\bcerc\b|\bnppa\b|\bnlem\b|\bcdsco\b|price\s+control|"
            r"price\s+cap|licensing|compliance\s+cost|schedule\s+m|market\s+coupling|"
            r"regulat(?:ory|ion)|tariff\s+order|environmental\s+clearance)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "capex_outlay",
        re.compile(
            r"\b(capex|capital\s+expenditure|national\s+infrastructure\s+pipeline|"
            r"pm\s+gati\s*shakti|budget\s+allocation|highway|railway|corridor|"
            r"amrut|jal\s+jeevan|metro|grid\s+expansion|public\s+investment)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "structural_reform",
        re.compile(
            r"\b(disinvestment|privatis|insolvency|\bibc\b|labour\s+code|"
            r"asset\s+monetisation|\bnmp\b|ease\s+of\s+doing\s+business|"
            r"digitisation|upi|ondc|land\s+reform|ppp\s+model)\b",
            re.IGNORECASE,
        ),
    ),
)

_HEADWIND_HINTS = re.compile(
    r"\b(bottleneck|delay|restriction|ban\b|shortfall|shortage|oversupply|"
    r"compliance\s+burden|import\s+dependen|outflow|headwind|disruption|penalty)\b",
    re.IGNORECASE,
)
_TAILWIND_HINTS = re.compile(
    r"\b(incentive|outlay|disburs|liberalis|streamlin|exemption|surge|"
    r"expansion|boost|support|allocation|target\s+exceeded)\b",
    re.IGNORECASE,
)

# Appended to the sector-analysis system prompt.
AXES_PROMPT = """\

8. **Macro Axes** — evaluate four independent transmission axes for this sector,
   each scored from -2 to +2 (-2 = severe headwind, -1 = mild headwind,
   0 = neutral or mixed, +1 = mild tailwind, +2 = strong tailwind):
   - "trade_tariff": import dependence (e.g. China APIs/components), customs/BCD/QCOs,
     anti-dumping protection, export duties/bans, FTAs, global tariffs
   - "regulatory_pricing": licensing, price caps (NPPA/NLEM), regulator actions
     (SEBI/RBI/CERC/CDSCO), compliance costs vs. ease-of-doing-business reforms
   - "monetary_credit": interest rate cycle, RBI liquidity/risk-weight norms,
     cost of capital, working-capital credit availability
   - "fiscal_demand": Union Budget capex/PLI outlays, GST/taxation, domestic demand
   Any non-zero score (-2, -1, +1, +2) REQUIRES a concrete cited figure or
   named policy action in "evidence"; without cited evidence, score 0.
"""

AXES_SCHEMA_FRAGMENT = """\
  "macro_axes": {
    "trade_tariff":       {"score": 0, "evidence": "string (cited figure or policy)"},
    "regulatory_pricing": {"score": 0, "evidence": "string"},
    "monetary_credit":    {"score": 0, "evidence": "string"},
    "fiscal_demand":      {"score": 0, "evidence": "string"}
  }"""


def normalize_lever(raw: object) -> str:
    """Normalise an extracted policy_lever label to the canonical vocabulary."""
    text = str(raw or "").strip().lower().replace("-", "_").replace(" ", "_")
    return text if text in POLICY_LEVERS else "general"


def normalize_direction(raw: object) -> str:
    """Normalise an extracted lever_direction label."""
    text = str(raw or "").strip().lower()
    return text if text in LEVER_DIRECTIONS else "neutral"


def infer_policy_lever(record: dict[str, Any]) -> str:
    """Infer a policy lever deterministically from a structured record's text."""
    explicit = record.get("policy_lever")
    if isinstance(explicit, str) and normalize_lever(explicit) != "general":
        return normalize_lever(explicit)

    blob = " ".join(
        str(record.get(k, "") or "")
        for k in (
            "policy_area",
            "proposal",
            "policy_change_details",
            "challenges_mentioned",
            "bottlenecks",
            "recommendations",
            "context",
        )
    )
    for lever, pattern in _LEVER_PATTERNS:
        if pattern.search(blob):
            return lever
    return "general"


def infer_lever_direction(record: dict[str, Any]) -> str:
    """Infer tailwind/headwind/mixed/neutral when lever_direction is absent."""
    explicit = record.get("lever_direction")
    if isinstance(explicit, str) and explicit.strip().lower() in LEVER_DIRECTIONS:
        return explicit.strip().lower()

    positive_blob = " ".join(
        str(record.get(k, "") or "")
        for k in ("proposal", "policy_change_details", "prior_execution_status", "on_ground_execution")
    )
    negative_blob = " ".join(
        str(record.get(k, "") or "")
        for k in ("challenges_mentioned", "bottlenecks")
    )
    has_pos = bool(_TAILWIND_HINTS.search(positive_blob))
    has_neg = bool(_HEADWIND_HINTS.search(negative_blob))
    if has_pos and has_neg:
        return "mixed"
    if has_pos:
        return "tailwind"
    if has_neg:
        return "headwind"
    return "neutral"


def enrich_record_axes(record: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of a policy record with policy_lever and lever_direction set."""
    return {
        **record,
        "policy_lever": infer_policy_lever(record),
        "lever_direction": infer_lever_direction(record),
    }


def _score_axis(raw: Any) -> tuple[int, str, str | None]:
    """Return (score in [-2, 2], evidence text, note). Malformed or uncited non-zero -> 0."""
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
    score = max(MIN_AXIS_SCORE, min(MAX_AXIS_SCORE, score))
    note = None
    if score != 0 and not evidence:
        score = 0
        note = "non-zero score reset to 0: no cited evidence"
    return score, evidence, note


def assess_macro_axes(raw_axes: Any) -> dict[str, Any]:
    """Normalise the model's 4-axis block and compute deterministic macro scores."""
    block = raw_axes if isinstance(raw_axes, dict) else {}
    notes: list[str] = []
    if not block:
        notes.append("model returned no macro_axes block")

    axes: dict[str, dict[str, Any]] = {}
    for axis in AXES:
        score, text, note = _score_axis(block.get(axis))
        axes[axis] = {"score": score, "evidence": text}
        if note:
            notes.append(f"{axis}: {note}")

    net_score = sum(AXIS_WEIGHTS[a] * (axes[a]["score"] / MAX_AXIS_SCORE) for a in AXES)
    net_rounded = round(net_score, 1)

    if net_rounded >= TAILWIND_THRESHOLD:
        regime = "TAILWIND"
    elif net_rounded <= HEADWIND_THRESHOLD:
        regime = "HEADWIND"
    else:
        regime = "BALANCED"

    tailwind_axes = [a for a in AXES if axes[a]["score"] >= 1]
    headwind_axes = [a for a in AXES if axes[a]["score"] <= -1]
    severe_headwinds = sum(1 for a in AXES if axes[a]["score"] == MIN_AXIS_SCORE)

    # Cap multiplier: missing block leaves existing stage cap unchanged (1.0).
    if not block:
        multiplier = 1.0
    elif regime == "HEADWIND" or severe_headwinds >= 2:
        multiplier = 0.5
    elif net_rounded < 0 or severe_headwinds == 1:
        multiplier = 0.75
    else:
        multiplier = 1.0

    return {
        "macro_axes": axes,
        "net_macro_score": net_rounded,
        "axis_regime": regime,
        "tailwind_axes": tailwind_axes,
        "headwind_axes": headwind_axes,
        "axis_cap_multiplier": multiplier,
        "axis_notes": notes,
    }


def apply_axes(result: dict[str, Any]) -> dict[str, Any]:
    """Attach deterministic macro-axis scores and tighten max_position_pct on headwinds."""
    assessed = assess_macro_axes(result.get("macro_axes"))
    out = {**result, **assessed}
    base_cap = out.get("max_position_pct")
    if isinstance(base_cap, (int, float)) and not isinstance(base_cap, bool):
        out["base_position_pct"] = round(float(base_cap), 2)
        out["max_position_pct"] = round(float(base_cap) * assessed["axis_cap_multiplier"], 2)
    return out
