"""
Which sleeve a holding belongs to, and what the latest policy analysis says about its sector.

A sleeve is derived, not guessed, wherever possible:

* funds are recognised from the security name (ETF, BEES, INDEX, FUND ...); a gold,
  silver, liquid, gilt or bond fund is ballast, any other fund is core;
* a direct stock follows the policy engine's view of its sector: stage 2 or later
  with a BUY / STRONG_BUY rating is "policy"; any other analysed sector is "option";
* a stock whose sector has no staged analysis stays unassigned until you run the
  analysis or assign it by hand.

A manual choice always wins (see the sleeve endpoint). Name matching is a heuristic and
will be wrong sometimes, which is why the override exists.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

from indian_portfolio_agent.portfolio.allocation import UNASSIGNED

_FUND_RE = re.compile(r"\b(ETF|BEES|INDEX|FUND|NIFTY\d*|SENSEX)\b", re.IGNORECASE)
_BALLAST_RE = re.compile(r"\b(GOLD|SILVER|LIQUID|GILT|BOND)\b", re.IGNORECASE)

_POLICY_RATINGS = frozenset({"BUY", "STRONG_BUY"})
_POLICY_MIN_STAGE = 2


@dataclass(frozen=True)
class SectorView:
    """The latest policy analysis for one sector."""

    sector: str
    stage: int | None  # None: analysed before evidence stages existed
    rating: str | None
    confidence: str | None
    max_position_pct: float | None
    run_id: str | None = None
    axis_regime: str | None = None
    net_macro_score: float | None = None
    headwind_axes: tuple[str, ...] = ()
    structural_theme: str = "NEUTRAL"
    structural_score: float | None = None
    policy_citations: tuple[str, ...] = ()


def _as_int(value: object) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _as_float(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def load_sector_views(outputs_dir: Path) -> dict[str, SectorView]:
    """Latest analysis per sector from ``RUN-*.json`` reports.

    Run ids are timestamps, so file-name order is chronological and a later run
    replaces an earlier one for the sectors it covers. Unreadable files are skipped.
    """
    views: dict[str, SectorView] = {}
    if not outputs_dir.is_dir():
        return views
    for path in sorted(outputs_dir.glob("RUN-*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            dives = data.get("sector_deep_dives")
        except (OSError, ValueError, AttributeError):
            continue
        if not isinstance(dives, dict):
            continue
        for sector, dive in dives.items():
            if not isinstance(dive, dict):
                continue
            raw_hw = dive.get("headwind_axes")
            hw = tuple(x for x in raw_hw if isinstance(x, str)) if isinstance(raw_hw, list) else ()
            views[sector] = SectorView(
                sector=sector,
                stage=_as_int(dive.get("evidence_stage")),
                rating=dive.get("rating") if isinstance(dive.get("rating"), str) else None,
                confidence=dive.get("confidence") if isinstance(dive.get("confidence"), str) else None,
                max_position_pct=_as_float(dive.get("max_position_pct")),
                run_id=path.stem,
                axis_regime=dive.get("axis_regime") if isinstance(dive.get("axis_regime"), str) else None,
                net_macro_score=_as_float(dive.get("net_macro_score")),
                headwind_axes=hw,
            )
    return views


def is_fund(name: str, isin: str = "") -> bool:
    """True when a holding is a mutual fund / ETF by name or Indian ``INF*`` ISIN."""
    return bool(_FUND_RE.search(name) or isin.strip().upper().startswith("INF"))


def default_sleeve(
    name: str,
    sector: str,
    views: dict[str, SectorView],
    isin: str = "",
) -> str:
    """Sleeve for a holding when the user has not chosen one."""
    if is_fund(name, isin):
        return "ballast" if _BALLAST_RE.search(name) else "core"
    view = views.get(sector)
    if view is None or view.stage is None:
        return UNASSIGNED
    if view.stage >= _POLICY_MIN_STAGE and view.rating in _POLICY_RATINGS:
        return "policy"
    return "option"
