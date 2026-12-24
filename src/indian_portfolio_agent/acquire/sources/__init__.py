"""Source adapters: each yields DocRefs for one publisher. Add a source by adding a function here."""
from __future__ import annotations

from collections.abc import Callable, Iterator

from indian_portfolio_agent.acquire.http import PoliteClient
from indian_portfolio_agent.acquire.manifest import DocRef

# name -> (discover function, default earliest fiscal-year start)
SOURCES: dict[str, tuple[Callable[..., Iterator[DocRef]], int]] = {}


def _register() -> None:
    from indian_portfolio_agent.acquire.sources import dea, indiabudget, rbi

    SOURCES["economic_survey"] = (indiabudget.discover_economic_survey, 2009)
    SOURCES["union_budget"] = (indiabudget.discover_union_budget, 2010)
    SOURCES["dea_mer"] = (dea.discover_dea_mer, 2010)
    SOURCES["rbi_policy"] = (rbi.discover_rbi_policy, 2010)
    SOURCES["rbi_fsr"] = (rbi.discover_rbi_fsr, 2010)
    SOURCES["rbi_annual_report"] = (rbi.discover_rbi_annual_report, 2010)


_register()
