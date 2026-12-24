"""
Stateless B2B portfolio diagnostic service (Plane B).

Evaluates any incoming holding list deterministically in memory against a published
``DiagnosticSnapshotBundle`` in <200ms—without database writes, PII storage, live
LLM calls, or buy/sell stock recommendations.
"""
from __future__ import annotations

import time
from dataclasses import asdict
from typing import Any

from indian_portfolio_agent.analysis.company_scorecard import default_archetype_for_sector
from indian_portfolio_agent.analysis.diagnostic_health import assess_portfolio_health
from indian_portfolio_agent.analysis.risk_transmission import assess_company_risk_transmission
from indian_portfolio_agent.api import schemas
from indian_portfolio_agent.portfolio.allocation import UNMAPPED_SECTOR, StrategyProfile
from indian_portfolio_agent.portfolio.growth_alignment import (
    GrowthHoldingIn,
    classify_growth_sleeve,
    evaluate_growth_portfolio,
    is_tracking_position,
)
from indian_portfolio_agent.portfolio.pms_service import _macro_to_schema
from indian_portfolio_agent.portfolio.sleeves import is_fund
from indian_portfolio_agent.portfolio.snapshot_store import DiagnosticSnapshotBundle

_RISK_BAND_ALIASES: dict[str, str] = {
    "low": "low",
    "conservative": "low",
    "medium": "medium",
    "balanced": "medium",
    "high": "high",
    "aggressive": "high",
}

SEBI_DIAGNOSTIC_DISCLOSURE = (
    "Automated quantitative diagnostics using pre-computed macro and financial rules. "
    "Risk indicators and alerts only — not personalized investment advice or buy/sell recommendations."
)


def normalize_risk_band(raw: str | None) -> str:
    return _RISK_BAND_ALIASES.get(str(raw or "medium").strip().lower(), "medium")


def _consolidate_holdings(raw_items: list[schemas.DiagnoseHoldingIn]) -> list[schemas.DiagnoseHoldingIn]:
    """Merge duplicate ISIN entries cleanly (e.g. multiple CDSL folios)."""
    grouped: dict[str, schemas.DiagnoseHoldingIn] = {}
    for item in raw_items:
        isin = item.isin.strip().upper()
        cur = grouped.get(isin)
        if cur is None:
            grouped[isin] = item.model_copy(update={"isin": isin, "name": item.name.strip() or isin})
        else:
            grouped[isin] = cur.model_copy(update={
                "quantity": cur.quantity + item.quantity,
                "buy_value": cur.buy_value + item.buy_value,
                "current_value": cur.current_value + item.current_value,
                "sector": cur.sector or item.sector,
                "manual_sleeve": cur.manual_sleeve or item.manual_sleeve,
            })
    return list(grouped.values())


def diagnose_portfolio(
    bundle: DiagnosticSnapshotBundle,
    body: schemas.DiagnoseRequest,
) -> schemas.DiagnoseResponse:
    """Run stateless deterministic diagnostics against an immutable snapshot bundle."""
    t0 = time.perf_counter()

    band = normalize_risk_band(body.risk_band)
    profile = StrategyProfile(
        risk_band=band,
        min_analysis_inr=float(body.min_analysis_inr),
        target_max_active_holdings=int(body.target_max_active_holdings),
    )

    items = _consolidate_holdings(body.holdings)
    growth_holdings: list[GrowthHoldingIn] = []
    unscored_tail_isins: set[str] = set()

    for item in items:
        master_entry = bundle.security_master.get(item.isin, {})
        sector = master_entry.get("canonical_sector") or item.sector or UNMAPPED_SECTOR
        growth_holdings.append(GrowthHoldingIn(
            isin=item.isin,
            name=item.name or item.isin,
            sector=sector,
            value=float(item.current_value),
            buy_value=float(item.buy_value),
            manual_sleeve=item.manual_sleeve,
        ))
        if (
            not is_tracking_position(item.current_value, item.buy_value, profile.min_analysis_inr)
            and not is_fund(item.name or item.isin, item.isin)
            and item.isin not in bundle.quarantined_isins
            and item.isin not in bundle.company_views
        ):
            unscored_tail_isins.add(item.isin)

    external = {str(k): float(v) for k, v in body.external_assets.items()}
    alignment = evaluate_growth_portfolio(
        growth_holdings,
        bundle.sector_views,
        bundle.company_views,
        external=external,
        watchlist=[],  # SEBI-light diagnostic: never emit buy/deployment picks
        profile=profile,
    )

    health = assess_portfolio_health(
        alignment,
        growth_holdings,
        bundle.company_views,
        bundle.sector_views,
        unscored_tail_isins=frozenset(unscored_tail_isins),
        quarantined_isins=bundle.quarantined_isins,
        profile=profile,
    )

    total_val = alignment.total_value
    diagnosed_holdings: list[schemas.DiagnoseHoldingOut] = []
    for gh in growth_holdings:
        sleeve, _ = classify_growth_sleeve(gh, bundle.sector_views, bundle.company_views, profile)
        if is_tracking_position(gh.value, gh.buy_value, profile.min_analysis_inr):
            status = "tracking"
        elif is_fund(gh.name, gh.isin):
            status = "fund"
        elif gh.isin in bundle.quarantined_isins:
            status = "quarantined"
        elif gh.isin in bundle.company_views:
            status = "scored"
        else:
            status = "unscored_tail"

        sc: dict[str, Any] = bundle.company_scorecards.get(gh.isin, {}) if status == "scored" else {}
        cv = bundle.company_views.get(gh.isin) if status == "scored" else None
        master_entry = bundle.security_master.get(gh.isin, {})
        sub_sec = str(sc.get("sub_sector") or master_entry.get("sub_sector") or "")
        role = str(sc.get("value_chain_role") or master_entry.get("value_chain_role") or "")
        sub_view = bundle.sub_sector_execution.get(sub_sec) if sub_sec else None
        sec_view = bundle.sector_views.get(gh.sector)
        arch = (
            sc.get("archetype")
            or master_entry.get("archetype")
            or (None if status in {"fund", "tracking"} else default_archetype_for_sector(gh.sector))
        )
        pnl_pct = round(((gh.value - gh.buy_value) / gh.buy_value * 100.0), 2) if gh.buy_value > 0 else 0.0
        wt_pct = round((gh.value / total_val * 100.0), 2) if total_val > 0 else 0.0
        evidence: dict[str, Any] = {}
        fin_ratios: dict[str, float] = {}
        risk_impacts: list[dict[str, str]] = []
        et: dict[str, Any] = sc.get("execution_trend") or {} if sc else {}
        if sc:
            transmission = assess_company_risk_transmission(
                scorecard=sc,
                macro_assess=bundle.macro_assessment,
                sector_view=sec_view,
                sub_sector_view=sub_view,
                active_claims=bundle.active_policy_claims,
                value_chain_role=role or "all",
            )
            fin_ratios = dict(transmission["company_ratios"])
            risk_impacts = list(transmission["triggered_risks"])
            evidence = {
                "summary": sc.get("summary", ""),
                "provenance": sc.get("provenance", "indexed"),
                "data_mix": sc.get("data_mix", sc.get("provenance", "indexed")),
                "enrichment_tier": sc.get("enrichment_tier", "financial_only"),
                "as_of_date": sc.get("as_of_date", ""),
                "qualitative_verified_at": sc.get("qualitative_verified_at", ""),
                "dimensions": sc.get("dimensions", {}),
                "policy_promise_checks": list(sc.get("policy_promise_checks") or []),
                "web_citations": list(sc.get("web_citations") or [])[:5],
                "transmission": {
                    "top_down_score": transmission["top_down_score"],
                    "bottom_up_execution": transmission["bottom_up_execution"],
                    "sub_sector_verdict": transmission["sub_sector_verdict"],
                    "summary": transmission["summary"],
                },
            }
            if et:
                evidence["trend"] = et

        diagnosed_holdings.append(schemas.DiagnoseHoldingOut(
            isin=gh.isin,
            name=gh.name,
            status=status,
            sector=gh.sector,
            sub_sector=sub_sec,
            value_chain_role=role,
            archetype=arch,
            sleeve=sleeve,
            weight_pct=wt_pct,
            current_value=round(gh.value, 2),
            buy_value=round(gh.buy_value, 2),
            pnl_pct=pnl_pct,
            company_stage=cv.company_stage if cv else None,
            learning_score=cv.learning_score if cv else None,
            cap_pct=cv.company_cap_pct if cv else None,
            sub_sector_verdict=sub_view.execution_verdict if sub_view else None,
            trend_regime=et.get("trend_regime") if et else None,
            trend_score=et.get("trend_score") if et else None,
            dma_state=et.get("dma_state") if et else None,
            divergence_signal=et.get("divergence_signal") if et else None,
            trend_patterns=list(et.get("detected_patterns") or []) if et else [],
            flags=list(cv.broken_link_flags) if cv else [],
            macro_clusters=list(cv.macro_clusters) if cv else [],
            financial_ratios=fin_ratios,
            policy_risk_impacts=risk_impacts,
            evidence_summary=evidence,
        ))

    diagnosed_holdings.sort(key=lambda h: -h.current_value)
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    return schemas.DiagnoseResponse(
        metadata=schemas.DiagnoseMetadataOut(
            snapshot_version=bundle.snapshot_version,
            ruleset_version=bundle.ruleset_version,
            scored_coverage_pct=health.scored_coverage_pct,
            unscored_tail_count=health.unscored_tail_count,
            unscored_tail_value=health.unscored_tail_value,
            quarantined_count=health.quarantined_count,
            latency_ms=latency_ms,
            sebi_disclosure=SEBI_DIAGNOSTIC_DISCLOSURE,
        ),
        macro_regime=_macro_to_schema(bundle.macro_snapshot, bundle.macro_assessment),
        portfolio_health=schemas.PortfolioHealthOut(
            composite_score=health.composite_score,
            sub_scores=[schemas.DiagnosticSubScoreOut(**asdict(s)) for s in health.sub_scores],
            total_value=alignment.total_value,
            active_direct_count=alignment.active_direct_count,
            sprawl_over_limit=alignment.sprawl_over_limit,
            contra_ceiling_breached=alignment.contra_ceiling_breached,
            contra_actual_pct=alignment.contra_actual_pct,
            effective_holdings=alignment.effective_holdings,
            effective_sectors=alignment.effective_sectors,
            sleeves=[schemas.GrowthSleeveOut(**asdict(r)) for r in alignment.sleeves],
            factor_clusters=[schemas.FactorClusterOut(**asdict(c)) for c in alignment.factor_clusters],
            position_flags=[schemas.GrowthPositionFlagOut(**asdict(f)) for f in alignment.position_flags],
            loser_triage=[
                schemas.LoserTriageOut(
                    isin=x.isin, name=x.name, sector=x.sector, sleeve=x.sleeve,
                    weight_pct=x.weight_pct, unrealised_pnl_pct=x.unrealised_pnl_pct,
                    unrealised_pnl=x.unrealised_pnl, reasons=list(x.reasons),
                )
                for x in alignment.loser_triage
            ],
            tracking_holdings=alignment.tracking_holdings,
            tail_holdings=alignment.tail_holdings,
            top_risks=[schemas.DiagnosticRiskOut(**asdict(r)) for r in health.top_risks],
        ),
        holdings=diagnosed_holdings,
    )
