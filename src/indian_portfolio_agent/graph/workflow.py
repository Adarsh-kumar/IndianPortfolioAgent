from __future__ import annotations

from typing import Any

from langgraph.graph import END, START, StateGraph

from indian_portfolio_agent.graph.nodes import (
    gap_analysis_node,
    web_research_node,
    sector_analysis_node,
    report_node,
)
from indian_portfolio_agent.graph.state import ResearchState, create_initial_state

def create_research_graph() -> StateGraph:
    """
    V3 reasoning graph:
      gap_analysis → web_research → sector_analysis → report

    gap_analysis reads static dossier and identifies data gaps + confidence.
    web_research uses targeted queries from gap_analysis (not blind template).
    sector_analysis combines all context for investability assessment.
    """
    g = StateGraph(ResearchState)
    g.add_node("gap_analysis", gap_analysis_node)
    g.add_node("web_research", web_research_node)
    g.add_node("sector_analysis", sector_analysis_node)
    g.add_node("report", report_node)

    g.add_edge(START, "gap_analysis")
    g.add_edge("gap_analysis", "web_research")
    g.add_edge("web_research", "sector_analysis")
    g.add_edge("sector_analysis", "report")
    g.add_edge("report", END)
    return g.compile()


async def run_research(
    *,
    sector_universe: list[str] | None = None,
    as_of_date: str | None = None,
    time_horizon: str = "1-3y",
    risk_band: str = "medium",
    constraints: dict[str, Any] | None = None,
    allow_web: bool = True,
    global_macro_brief: str = "",
) -> ResearchState:
    graph = create_research_graph()
    state = create_initial_state(
        as_of_date=as_of_date,
        time_horizon=time_horizon,
        risk_band=risk_band,
        sector_universe=sector_universe,
        allow_web=allow_web,
        global_macro_brief=global_macro_brief,
    )
    if constraints:
        state["constraints"] = constraints

    return await graph.ainvoke(state)
