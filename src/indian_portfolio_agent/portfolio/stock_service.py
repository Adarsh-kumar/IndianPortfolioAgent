"""
Unified single-stock diagnostic & verification service (Plane B read + Plane A verify).

Powers both the CLI (``cli/analyse_stock.py``) and REST endpoints
(``GET /v1/stock/{isin}`` and ``POST /v1/stock/{isin}/verify``).
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict
from pathlib import Path
from typing import Any

from sqlalchemy.orm import Session

from indian_portfolio_agent.analysis.company_scorecard import default_archetype_for_sector
from indian_portfolio_agent.analysis.risk_transmission import assess_company_risk_transmission
from indian_portfolio_agent.portfolio.diagnostic_service import SEBI_DIAGNOSTIC_DISCLOSURE
from indian_portfolio_agent.portfolio.snapshot_store import (
    DiagnosticSnapshotBundle,
    build_bundle_from_local_state,
)
from indian_portfolio_agent.retrieve.providers import CompanyWebFn, resolve_company_scorecards
from indian_portfolio_agent.store.sector_map import UNMAPPED_SECTOR


def resolve_stock_isin(
    query: str,
    security_master: Mapping[str, Mapping[str, str]],
    scorecards: Mapping[str, Mapping[str, Any]] | None = None,
) -> str | None:
    """Resolve ISIN, NSE symbol, or company name substring to an uppercase ISIN."""
    raw = query.strip()
    if not raw:
        return None
    upper = raw.upper()

    if upper in security_master or (scorecards and upper in scorecards):
        return upper

    # Exact symbol match in security_master
    for isin, meta in security_master.items():
        if str(meta.get("symbol") or "").strip().upper() == upper:
            return isin.upper()

    # Exact then substring name match
    q_low = raw.lower()
    for isin, meta in security_master.items():
        if str(meta.get("name") or "").strip().lower() == q_low:
            return isin.upper()
    if scorecards:
        for isin, sc in scorecards.items():
            if str(sc.get("name") or "").strip().lower() == q_low:
                return isin.upper()

    for isin, meta in security_master.items():
        if q_low in str(meta.get("name") or "").strip().lower():
            return isin.upper()
    if scorecards:
        for isin, sc in scorecards.items():
            if q_low in str(sc.get("name") or "").strip().lower():
                return isin.upper()
    return None


def diagnose_single_stock(
    bundle: DiagnosticSnapshotBundle,
    query: str,
) -> dict[str, Any] | None:
    """Assemble the complete Quant + Qual + Macro + Risk Transmission dossier from a snapshot."""
    isin = resolve_stock_isin(query, bundle.security_master, bundle.company_scorecards)
    if isin is None:
        return None

    master_entry = bundle.security_master.get(isin, {})
    sc = dict(bundle.company_scorecards.get(isin) or {})
    cv = bundle.company_views.get(isin)
    status = (
        "quarantined"
        if isin in bundle.quarantined_isins
        else ("scored" if sc else "unscored_tail")
    )

    sector = str(sc.get("sector") or master_entry.get("canonical_sector") or UNMAPPED_SECTOR)
    name = str(sc.get("name") or master_entry.get("name") or isin)
    symbol = str(master_entry.get("symbol") or sc.get("symbol") or "")
    sub_sec = str(sc.get("sub_sector") or master_entry.get("sub_sector") or "")
    role = str(sc.get("value_chain_role") or master_entry.get("value_chain_role") or "")
    arch = str(sc.get("archetype") or master_entry.get("archetype") or default_archetype_for_sector(sector))

    sec_view = bundle.sector_views.get(sector)
    sub_view = bundle.sub_sector_execution.get(sub_sec) if sub_sec else None

    transmission: dict[str, Any] = {
        "triggered_risks": [],
        "company_ratios": sc.get("financial_ratios") or {},
        "top_down_score": sub_view.top_down_score if sub_view else None,
        "bottom_up_execution": sub_view.bottom_up_execution if sub_view else None,
        "sub_sector_verdict": sub_view.execution_verdict if sub_view else None,
        "summary": "No scored quantitative ratios available for risk transmission.",
    }
    if sc:
        transmission = assess_company_risk_transmission(
            scorecard=sc,
            macro_assess=bundle.macro_assessment,
            sector_view=sec_view,
            sub_sector_view=sub_view,
            active_claims=bundle.active_policy_claims,
            value_chain_role=role or "all",
        )

    sec_payload = (
        {
            "sector": sec_view.sector,
            "stage": sec_view.stage,
            "rating": sec_view.rating,
            "confidence": sec_view.confidence,
            "max_position_pct": sec_view.max_position_pct,
            "axis_regime": sec_view.axis_regime,
            "net_macro_score": sec_view.net_macro_score,
            "structural_theme": sec_view.structural_theme,
            "structural_score": sec_view.structural_score,
            "headwind_axes": list(sec_view.headwind_axes),
            "policy_citations": list(sec_view.policy_citations),
        }
        if sec_view
        else None
    )

    return {
        "isin": isin,
        "symbol": symbol,
        "name": name,
        "status": status,
        "snapshot_version": bundle.snapshot_version,
        "ruleset_version": bundle.ruleset_version,
        "sector": sector,
        "sub_sector": sub_sec,
        "value_chain_role": role,
        "archetype": arch,
        "data_mix": str(sc.get("data_mix") or sc.get("provenance") or ("none" if not sc else "indexed")),
        "enrichment_tier": str(sc.get("enrichment_tier") or "unknown"),
        "as_of_date": str(sc.get("as_of_date") or ""),
        "qualitative_verified_at": str(sc.get("qualitative_verified_at") or ""),
        "company_stage": cv.company_stage if cv else sc.get("company_stage"),
        "learning_score": cv.learning_score if cv else sc.get("learning_score"),
        "company_cap_pct": cv.company_cap_pct if cv else sc.get("company_cap_pct"),
        "broken_link_flags": list(cv.broken_link_flags) if cv else list(sc.get("broken_link_flags") or ()),
        "macro_clusters": list(cv.macro_clusters) if cv else [],
        "dimensions": sc.get("dimensions") or {},
        "financial_ratios": dict(transmission["company_ratios"]),
        "execution_trend": sc.get("execution_trend") or {},
        "policy_promise_checks": list(sc.get("policy_promise_checks") or ()),
        "bound_policy_claims": list(sc.get("bound_policy_claims") or ()),
        "web_citations": list(sc.get("web_citations") or ()),
        "summary": str(sc.get("summary") or ""),
        "sector_view": sec_payload,
        "sub_sector_execution": sub_view.to_dict() if sub_view else None,
        "risk_transmission": {
            "triggered_risks": list(transmission["triggered_risks"]),
            "top_down_score": transmission["top_down_score"],
            "bottom_up_execution": transmission["bottom_up_execution"],
            "sub_sector_verdict": transmission["sub_sector_verdict"],
            "summary": transmission["summary"],
        },
        "macro_assessment": asdict(bundle.macro_assessment),
        "sebi_disclosure": SEBI_DIAGNOSTIC_DISCLOSURE,
    }


def verify_single_stock(
    session: Session,
    query: str,
    *,
    data_dir: Path,
    outputs_dir: Path,
    force_refresh: bool = True,
    web_fn: CompanyWebFn | None = None,
) -> tuple[dict[str, Any] | None, DiagnosticSnapshotBundle]:
    """Run Plane A qualitative verification seeded by indexed metrics & rebuild bundle."""
    baseline = build_bundle_from_local_state(session, data_dir=data_dir, outputs_dir=outputs_dir)
    isin = resolve_stock_isin(query, baseline.security_master, baseline.company_scorecards)
    if isin is None:
        return None, baseline

    master_entry = baseline.security_master.get(isin, {})
    sc = baseline.company_scorecards.get(isin, {})
    name = str(sc.get("name") or master_entry.get("name") or isin)
    sector = str(sc.get("sector") or master_entry.get("canonical_sector") or UNMAPPED_SECTOR)

    resolve_company_scorecards(
        session,
        [(isin, name, sector)],
        allow_web=True,
        force_refresh=force_refresh,
        web_fn=web_fn,
    )
    session.commit()

    refreshed = build_bundle_from_local_state(session, data_dir=data_dir, outputs_dir=outputs_dir)
    return diagnose_single_stock(refreshed, isin), refreshed
