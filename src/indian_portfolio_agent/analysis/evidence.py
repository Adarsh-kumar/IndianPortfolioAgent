"""
Evidence-stage scoring for a sector analysis. Pure functions, no I/O.

The model is asked only to report *what it found* for four questions, each scored
0-3 with a cited figure. Code, not the model, then decides the stage, so the same
evidence always gives the same stage and the same position cap.

Stages (a policy moves through them in order):

    1 Announced   a credible policy exists (peer-economy precedent, budget line)
    2 Funded      money is actually moving (allocation spent, incentives disbursed)
    3 Converting  funding is turning into orders, capacity or output
    4 Earnings    results show up in company earnings, margins or ROCE

A stage is reached only if that question and every earlier one scored at least
``GATE_SCORE``. A strong later stage never makes up for a weak earlier one.
"""
from __future__ import annotations

from typing import Any

DIMENSIONS: tuple[str, ...] = ("policy", "funding", "conversion", "earnings")
STAGE_NAMES: dict[int, str] = {
    0: "No evidence",
    1: "Announced",
    2: "Funded",
    3: "Converting",
    4: "Earnings confirmed",
}

MAX_DIM_SCORE = 3
GATE_SCORE = 2  # "moderate" evidence or better clears a stage

# Weight of each question in the 0-100 execution score (sums to 100). Later stages
# count for more because they are harder to fake and closer to money.
WEIGHTS: dict[str, int] = {"policy": 10, "funding": 25, "conversion": 30, "earnings": 35}

# Largest single-stock weight (% of portfolio) a stage supports before adjustments.
STAGE_CAP_PCT: dict[int, float] = {0: 0.0, 1: 1.0, 2: 2.0, 3: 4.0, 4: 6.0}

# Multipliers applied to the stage cap. Unknown labels get the 0.5 default.
RATING_FACTOR: dict[str, float] = {
    "STRONG_BUY": 1.0, "BUY": 1.0, "HOLD": 0.5, "CAUTIOUS": 0.25, "AVOID": 0.0,
}
CONFIDENCE_FACTOR: dict[str, float] = {"HIGH": 1.0, "MEDIUM": 0.75, "LOW": 0.5}
_UNKNOWN_FACTOR = 0.5

# Appended to the sector-analysis system prompt.
EVIDENCE_PROMPT = """\

7. **Evidence** — score how far this sector's policy has actually progressed,
   0-3 for each question (0 = nothing found, 1 = weak or indirect,
   2 = moderate, 3 = strong):
   - "policy": a credible policy exists (announced, budget line, peer-economy precedent)
   - "funding": money is moving (allocation spent, incentives disbursed vs sanctioned)
   - "conversion": funding is becoming orders, capacity, or production
   - "earnings": results are visible in company earnings, margins, or ROCE
   A score of 2 or 3 REQUIRES a concrete cited figure in "evidence"; with no
   figure, score 1. Score each question on its own: a strong "policy" score says
   nothing about "funding". Score what the sources show, not what is likely.
"""

# Added to the JSON schema block in the system prompt.
EVIDENCE_SCHEMA_FRAGMENT = """\
  "evidence": {
    "policy":     {"score": 0, "evidence": "string (cited figure or source)"},
    "funding":    {"score": 0, "evidence": "string"},
    "conversion": {"score": 0, "evidence": "string"},
    "earnings":   {"score": 0, "evidence": "string"}
  }"""


def _score_dimension(raw: Any) -> tuple[int, str, str | None]:
    """Return (score, evidence text, note). Anything malformed scores 0."""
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


def assess_evidence(raw_evidence: Any) -> dict[str, Any]:
    """Normalise the model's evidence block and derive stage and execution score."""
    block = raw_evidence if isinstance(raw_evidence, dict) else {}
    notes: list[str] = []
    if not block:
        notes.append("model returned no evidence block")

    scores: dict[str, dict[str, Any]] = {}
    for dim in DIMENSIONS:
        score, text, note = _score_dimension(block.get(dim))
        scores[dim] = {"score": score, "evidence": text}
        if note:
            notes.append(f"{dim}: {note}")

    stage = 0
    for dim in DIMENSIONS:
        if scores[dim]["score"] >= GATE_SCORE:
            stage += 1
        else:
            break

    composite = sum(WEIGHTS[d] * scores[d]["score"] / MAX_DIM_SCORE for d in DIMENSIONS)
    return {
        "evidence": scores,
        "evidence_stage": stage,
        "stage_name": STAGE_NAMES[stage],
        "execution_score": round(composite, 1),
        "stage_notes": notes,
    }


def position_cap_pct(stage: int | None, rating: str | None, confidence: str | None) -> float:
    """Largest single-stock weight (% of portfolio) this sector's evidence supports."""
    base = STAGE_CAP_PCT.get(stage if isinstance(stage, int) else 0, 0.0)
    r = RATING_FACTOR.get(str(rating), _UNKNOWN_FACTOR)
    c = CONFIDENCE_FACTOR.get(str(confidence), _UNKNOWN_FACTOR)
    return round(base * r * c, 2)


def apply_evidence(result: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of a sector analysis with stage, score and position cap added."""
    out = {**result, **assess_evidence(result.get("evidence"))}
    out["max_position_pct"] = position_cap_pct(
        out["evidence_stage"], out.get("rating"), out.get("confidence")
    )
    return out
