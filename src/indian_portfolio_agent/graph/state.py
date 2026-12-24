"""
Shared state for the LangGraph research pipeline.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, TypedDict


class ResearchState(TypedDict):
    # Run metadata
    run_id: str
    as_of_date: str
    time_horizon: str  # e.g. "1-3y"
    risk_band: str  # e.g. "low", "medium"
    constraints: dict[str, Any]

    # Sector analysis
    sector_universe: list[str]
    allow_web: bool
    global_macro_brief: str
    gap_analysis: dict[str, dict[str, Any]]  # sector -> {confidence, queries, missing}
    web_research: dict[str, dict[str, Any]]  # sector -> {text, citations, num_sources}
    sector_deep_dives: dict[str, dict[str, Any]]

    # Report
    report_artifacts: dict[str, Any]

    # Quality
    warnings: list[str]
    open_questions: list[str]
    errors: list[str]


def create_initial_state(
    run_id: str | None = None,
    as_of_date: str | None = None,
    time_horizon: str = "1-3y",
    risk_band: str = "medium",
    sector_universe: list[str] | None = None,
    allow_web: bool = True,
    global_macro_brief: str = "",
) -> ResearchState:
    if run_id is None:
        run_id = f"RUN-{datetime.now().strftime('%Y%m%d%H%M%S')}"
    if as_of_date is None:
        as_of_date = datetime.now().date().isoformat()

    return ResearchState(
        run_id=run_id,
        as_of_date=as_of_date,
        time_horizon=time_horizon,
        risk_band=risk_band,
        constraints={},
        sector_universe=sector_universe or [],
        allow_web=allow_web,
        global_macro_brief=global_macro_brief,
        gap_analysis={},
        web_research={},
        sector_deep_dives={},
        report_artifacts={},
        warnings=[],
        open_questions=[],
        errors=[],
    )

