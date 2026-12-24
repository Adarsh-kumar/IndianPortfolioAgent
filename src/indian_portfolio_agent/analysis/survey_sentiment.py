"""
Economic Survey Sector Policy Sentiment Compiler & Loader.
Pure Python, zero ChromaDB/DB/web imports.

Distills multi-year structured Economic Survey policy records into bounded,
auditable sector sentiment metrics stored in ``data/economic_survey_sentiment.yaml``
so runtime snapshot builds stay deterministic and ChromaDB-free.
"""
from __future__ import annotations

import json
import re
from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

_YEAR_WEIGHTS: dict[int, float] = {
    2026: 1.00,
    2025: 0.75,
    2024: 0.45,
    2023: 0.25,
    2022: 0.15,
}

_DIR_SCORES: dict[str, float] = {
    "tailwind": 1.0,
    "headwind": -1.0,
    "mixed": -0.25,
    "neutral": 0.0,
}

_FRICTION_KEYWORDS_RE = re.compile(
    r"\b(delay|slow|lag|shortfall|bottleneck|stalled|deficit|constrained|"
    r"challenge|risk|inflation|dumping|overcapacity|tight|curb|litigation|non-?compliance)\b",
    re.I,
)


@dataclass(frozen=True)
class SurveySectorSentiment:
    """Aggregated multi-year Economic Survey sentiment & execution friction per sector."""

    sector: str
    record_count: int
    latest_year: int
    net_thrust_pct: float        # -100..+100 weighted (tailwind - headwind)
    friction_ratio: float        # 0..1 share with challenges / regulatory curbs / lag
    reg_curb_share: float        # 0..1 share of regulatory_price_control / rbi_credit_rates
    sentiment_score: float       # -100..+100 effective score after friction discount
    survey_reg_bias: int         # -1, 0, +1 contribution to regulatory_pricing axis
    survey_fiscal_bias: int      # -1, 0, +1 contribution to fiscal_demand axis
    top_levers: tuple[str, ...] = ()
    key_challenge_note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "top_levers": list(self.top_levers)}

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> SurveySectorSentiment:
        return cls(
            sector=str(raw.get("sector") or ""),
            record_count=int(raw.get("record_count", 0)),
            latest_year=int(raw.get("latest_year", 0)),
            net_thrust_pct=float(raw.get("net_thrust_pct", 0.0)),
            friction_ratio=float(raw.get("friction_ratio", 0.0)),
            reg_curb_share=float(raw.get("reg_curb_share", 0.0)),
            sentiment_score=float(raw.get("sentiment_score", 0.0)),
            survey_reg_bias=int(raw.get("survey_reg_bias", 0)),
            survey_fiscal_bias=int(raw.get("survey_fiscal_bias", 0)),
            top_levers=tuple(raw.get("top_levers") or ()),
            key_challenge_note=str(raw.get("key_challenge_note") or ""),
        )


def _year_weight(year: int) -> float:
    if year in _YEAR_WEIGHTS:
        return _YEAR_WEIGHTS[year]
    if year > 2026:
        return 1.0
    return 0.10


def compile_survey_sentiment_from_records(
    records: Iterable[Mapping[str, Any]],
) -> dict[str, SurveySectorSentiment]:
    """Aggregate raw Economic Survey metadata/full_record entries by canonical sector."""
    by_sec: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for rec in records:
        sec = str(rec.get("canonical_sector") or rec.get("sector") or "").strip()
        if not sec or sec == "Unmapped":
            continue
        full_raw = rec.get("full_record")
        parsed_full: dict[str, Any] = {}
        if isinstance(full_raw, str) and full_raw.strip():
            try:
                val = json.loads(full_raw)
                if isinstance(val, dict):
                    parsed_full = val
            except ValueError:
                parsed_full = {}
        elif isinstance(full_raw, dict):
            parsed_full = full_raw

        by_sec[sec].append({
            "year": int(rec.get("year") or parsed_full.get("year") or 2024),
            "lever_direction": str(rec.get("lever_direction") or parsed_full.get("lever_direction") or "neutral").strip().lower(),
            "policy_lever": str(rec.get("policy_lever") or parsed_full.get("policy_lever") or "general").strip().lower(),
            "challenges_mentioned": str(parsed_full.get("challenges_mentioned") or rec.get("challenges_mentioned") or "").strip(),
            "prior_execution_status": str(parsed_full.get("prior_execution_status") or rec.get("prior_execution_status") or "").strip(),
        })

    out: dict[str, SurveySectorSentiment] = {}
    for sec, rows in sorted(by_sec.items()):
        total_w = 0.0
        thrust_num = 0.0
        friction_num = 0.0
        curb_num = 0.0
        lever_weights: dict[str, float] = defaultdict(float)
        latest_yr = 0
        latest_challenge = ""
        latest_challenge_yr = -1

        for r in rows:
            yr = r["year"]
            latest_yr = max(latest_yr, yr)
            w = _year_weight(yr)
            total_w += w

            d_val = _DIR_SCORES.get(r["lever_direction"], 0.0)
            thrust_num += d_val * w

            lev = r["policy_lever"]
            if lev and lev != "general":
                lever_weights[lev] += w

            chal = r["challenges_mentioned"]
            exec_st = r["prior_execution_status"]
            has_chal = bool(chal and chal.upper() not in {"N/A", "NONE", "NIL", "-"})
            has_exec_lag = bool(exec_st and _FRICTION_KEYWORDS_RE.search(exec_st))
            is_curb = lev in {"regulatory_price_control", "rbi_credit_rates"}

            if is_curb:
                curb_num += w
            if r["lever_direction"] in {"headwind", "mixed"} or has_chal or has_exec_lag:
                # Headwinds count full friction; neutral record citing challenge counts 0.75
                f_mult = 1.0 if (r["lever_direction"] == "headwind" or has_exec_lag) else 0.75
                friction_num += w * f_mult

            if has_chal and yr >= latest_challenge_yr and len(chal) > 12:
                latest_challenge_yr = yr
                latest_challenge = chal[:180]

        den = total_w or 1.0
        net_thrust_pct = round((thrust_num / den) * 100.0, 1)
        friction_ratio = round(min(1.0, friction_num / den), 3)
        reg_curb_share = round(min(1.0, curb_num / den), 3)

        # Effective sentiment starts from policy thrust, tempered honestly by
        # documented Survey execution challenges & regulatory curbs.
        raw_sent = net_thrust_pct - (friction_ratio * 28.0) - (reg_curb_share * 22.0)
        sentiment_score = round(max(-100.0, min(100.0, raw_sent)), 1)

        if reg_curb_share >= 0.14 or sentiment_score <= -20.0:
            reg_bias = -1
        elif net_thrust_pct >= 18.0 and friction_ratio < 0.45:
            reg_bias = 1
        else:
            reg_bias = 0

        if net_thrust_pct >= 18.0 and friction_ratio < 0.55:
            fiscal_bias = 1
        elif sentiment_score <= -15.0 or (friction_ratio >= 0.65 and net_thrust_pct < 5.0):
            fiscal_bias = -1
        else:
            fiscal_bias = 0

        top_levers = tuple(
            k for k, _ in sorted(lever_weights.items(), key=lambda kv: kv[1], reverse=True)[:3]
        )
        out[sec] = SurveySectorSentiment(
            sector=sec,
            record_count=len(rows),
            latest_year=latest_yr,
            net_thrust_pct=net_thrust_pct,
            friction_ratio=friction_ratio,
            reg_curb_share=reg_curb_share,
            sentiment_score=sentiment_score,
            survey_reg_bias=reg_bias,
            survey_fiscal_bias=fiscal_bias,
            top_levers=top_levers,
            key_challenge_note=latest_challenge,
        )

    return out


def save_survey_sentiment(
    sentiments: Mapping[str, SurveySectorSentiment],
    dest_path: Path,
) -> Path:
    import yaml

    payload = {
        "sectors": [s.to_dict() for s in sorted(sentiments.values(), key=lambda x: x.sector)]
    }
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    dest_path.write_text(
        yaml.safe_dump(payload, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    return dest_path


def load_survey_sentiment(path: Path | None) -> dict[str, SurveySectorSentiment]:
    """Load compiled Economic Survey sentiment metrics from YAML."""
    if path is None or not path.is_file():
        return {}
    import yaml

    parsed = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    entries = parsed.get("sectors", []) if isinstance(parsed, dict) else []
    out: dict[str, SurveySectorSentiment] = {}
    for item in entries:
        if not isinstance(item, dict) or not item.get("sector"):
            continue
        row = SurveySectorSentiment.from_dict(item)
        out[row.sector] = row
    return out
