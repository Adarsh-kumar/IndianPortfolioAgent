"""
Extensible Context Providers for Global Macro, Sectors, and Companies.

Resolution order at every layer:
1. Local indexed grounding (``macro_indicators``, ``company_metrics``, ChromaDB)
2. Local TTL cache (``research_cache``)
3. Targeted web search fallback (when ``allow_web=True``)

Indexed data always overrides web-derived fields when both exist, and setting
``allow_web=False`` disables live web calls cleanly for look-ahead-safe backtests.
"""
from __future__ import annotations

import json
import logging
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime, timedelta
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from indian_portfolio_agent.analysis.company_scorecard import (
    apply_company_scorecard,
    default_archetype_for_sector,
)
from indian_portfolio_agent.analysis.macro_regime import (
    GlobalMacroSnapshot,
    MacroRegimeAssessment,
    assess_macro_regime,
    format_macro_brief_for_prompt,
    snapshot_from_dict,
)
from indian_portfolio_agent.analysis.trend_patterns import analyze_execution_trend
from indian_portfolio_agent.db.models import (
    CompanyMetric,
    CompanyMetricHistory,
    MacroIndicator,
    ResearchCache,
)
from indian_portfolio_agent.portfolio.grounding import (
    derive_company_payload_from_metrics,
    extract_qualitative_fields,
    merge_company_quant_and_qual,
)
from indian_portfolio_agent.portfolio.sectors import load_security_master
from indian_portfolio_agent.retrieve.qualitative_store import (
    load_company_qualitative_map,
    upsert_company_qualitative,
)

log = logging.getLogger(__name__)

MACRO_TTL_DAYS = 7
COMPANY_TTL_DAYS = 90

MacroWebFn = Callable[[str], dict[str, Any]]
CompanyWebFn = Callable[[str, str, str, str], dict[str, Any]]


def _is_fresh(fetched_at: datetime, ttl_days: int) -> bool:
    ts = fetched_at if fetched_at.tzinfo is not None else fetched_at.replace(tzinfo=UTC)
    return datetime.now(UTC) - ts <= timedelta(days=ttl_days)


def _read_cache(session: Session, key: str, ttl_days: int) -> dict[str, Any] | None:
    row = session.get(ResearchCache, key)
    if row is None or not _is_fresh(row.fetched_at, ttl_days):
        return None
    try:
        data = json.loads(row.payload_json)
        return data if isinstance(data, dict) else None
    except ValueError:
        return None


def _write_cache(session: Session, key: str, kind: str, provenance: str, payload: dict[str, Any]) -> None:
    row = session.get(ResearchCache, key)
    encoded = json.dumps(payload)
    now = datetime.now(UTC)
    if row is None:
        session.add(ResearchCache(
            cache_key=key, kind=kind, provenance=provenance, payload_json=encoded, fetched_at=now
        ))
    else:
        row.provenance = provenance
        row.payload_json = encoded
        row.fetched_at = now
    session.flush()


def _indexed_macro_overrides(session: Session, as_of_date: str) -> dict[str, dict[str, Any]]:
    """Load latest indexed MacroIndicator per series_id on or before ``as_of_date``."""
    stmt = select(MacroIndicator).order_by(MacroIndicator.obs_date.desc(), MacroIndicator.id.desc())
    rows = list(session.scalars(stmt))
    latest: dict[str, dict[str, Any]] = {}
    for r in rows:
        if as_of_date and r.published_at and r.published_at > as_of_date:
            continue
        if r.series_id not in latest:
            latest[r.series_id] = {
                "value": r.value,
                "as_of": r.obs_date,
                "provenance": "indexed",
                "source_ref": f"{r.source} ({r.obs_date})",
            }
    return latest


def resolve_global_macro(
    session: Session,
    *,
    as_of_date: str | None = None,
    allow_web: bool = True,
    force_refresh: bool = False,
    web_fn: MacroWebFn | None = None,
) -> tuple[GlobalMacroSnapshot, MacroRegimeAssessment, str]:
    """Return ``(snapshot, assessment, prompt_brief)`` using indexed + cache + web."""
    effective_date = as_of_date or datetime.now(UTC).date().isoformat()
    payload: dict[str, Any] | None = None if force_refresh else _read_cache(session, "macro:global", MACRO_TTL_DAYS)

    if payload is None and allow_web:
        if web_fn is None:
            from indian_portfolio_agent.retrieve.web_research import research_global_macro as _default_macro_web
            web_fn = _default_macro_web
        try:
            payload = dict(web_fn(effective_date))
            payload.setdefault("as_of_date", effective_date)
            _write_cache(session, "macro:global", "macro", "web", payload)
        except Exception as exc:
            log.warning("Global macro web research failed: %s", exc)
            payload = {"as_of_date": effective_date}
    elif payload is None:
        payload = {"as_of_date": effective_date}

    # Indexed macro indicators always win over cached/web values.
    merged = dict(payload)
    overrides = _indexed_macro_overrides(session, effective_date)
    merged.update(overrides)
    merged["as_of_date"] = effective_date

    snap = snapshot_from_dict(merged)
    assessment = assess_macro_regime(snap)
    brief = format_macro_brief_for_prompt(snap, assessment)
    return snap, assessment, brief


def resolve_company_scorecards(
    session: Session,
    companies: list[tuple[str, str, str]],  # (isin, name, sector)
    *,
    global_macro_brief: str = "",
    allow_web: bool = True,
    force_refresh: bool = False,
    web_fn: CompanyWebFn | None = None,
    web_confidence_factor: float = 1.0,
    max_workers: int = 4,
) -> dict[str, dict[str, Any]]:
    """Resolve company scorecards from indexed metrics -> cache -> concurrent web search."""
    unique = list({c[0].upper(): (c[0].upper(), c[1], c[2]) for c in companies}.values())
    if not unique:
        return {}

    isins = [c[0] for c in unique]
    master = load_security_master()
    indexed_rows = {
        r.isin.upper(): r
        for r in session.scalars(select(CompanyMetric).where(CompanyMetric.isin.in_(isins)))
    }
    qual_rows = load_company_qualitative_map(session, isins=isins)

    results: dict[str, dict[str, Any]] = {}
    quant_by_isin: dict[str, dict[str, Any]] = {}
    to_fetch: list[tuple[str, str, str, dict[str, Any] | None]] = []

    for isin, name, sector in unique:
        master_entry = master.get(isin, {})
        meta = {
            "isin": isin,
            "name": name,
            "sector": sector,
            "archetype": master_entry.get("archetype") or default_archetype_for_sector(sector),
            "sub_sector": master_entry.get("sub_sector") or "",
            "value_chain_role": master_entry.get("value_chain_role") or "",
        }
        quant_row: dict[str, Any] | None = None
        idx = indexed_rows.get(isin)
        if idx is not None:
            try:
                parsed = json.loads(idx.metrics_json)
                if isinstance(parsed, dict):
                    parsed.setdefault("isin", isin)
                    parsed.setdefault("name", idx.name or name)
                    parsed.setdefault("sector", sector)
                    parsed.setdefault("as_of_date", idx.as_of_date)
                    quant_row = parsed
                    quant_by_isin[isin] = parsed
            except Exception as exc:
                log.warning("Failed to parse indexed metrics for %s: %s", isin, exc)

        qual_payload: dict[str, Any] | None = None
        if not force_refresh:
            qual_payload = qual_rows.get(isin)
            if qual_payload is None:
                cached = _read_cache(session, f"company:{isin}", COMPANY_TTL_DAYS)
                if cached is not None:
                    qual_payload = cached

        has_genuine_qual = bool(extract_qualitative_fields(qual_payload)) if qual_payload else False
        quant_has_qual = bool(
            quant_row
            and quant_row.get("qualification_score") is not None
            and quant_row.get("repeatability_score") is not None
        )

        # Never short-circuit qualitative enrichment for financial-only CompanyMetric rows:
        # if allow_web=True and explicit qualitative scores are absent (or force_refresh),
        # seed the LangGraph workflow with indexed quantitative numbers.
        if allow_web and (force_refresh or (not has_genuine_qual and not quant_has_qual)):
            to_fetch.append((isin, name, sector, quant_row))
            continue

        if quant_row is not None or qual_payload is not None:
            results[isin] = merge_company_quant_and_qual(
                quant_row,
                qual_payload,
                fallback_meta=meta,
                web_confidence_factor=web_confidence_factor,
            )

    if to_fetch and allow_web:
        claims = ()
        theses: dict[str, Any] = {}
        if web_fn is None:
            from indian_portfolio_agent.analysis.policy_claims import (
                load_house_policy_theses,
                load_policy_claims,
            )
            from indian_portfolio_agent.analysis.policy_context import load_analyst_query_config
            from indian_portfolio_agent.analysis.sector_quant_pulse import load_sector_quant_pulses
            from indian_portfolio_agent.analysis.survey_sentiment import load_survey_sentiment
            from indian_portfolio_agent.retrieve.web_research import research_company_scorecard as _default_co_web
            from indian_portfolio_agent.store.paths import get_paths

            data_dir = get_paths().data_dir
            claims = tuple(load_policy_claims(data_dir / "policy_claims.yaml"))
            theses = load_house_policy_theses(data_dir / "house_policy_thesis.yaml")
            analyst_cfg = load_analyst_query_config(data_dir / "analyst_query_config.yaml")
            sec_pulses, sub_pulses = load_sector_quant_pulses(data_dir / "india_sector_quant.yaml")
            survey_map = load_survey_sentiment(data_dir / "economic_survey_sentiment.yaml")

            # Preload multi-period trend summaries cleanly in main DB thread
            fetch_isins = [row[0] for row in to_fetch]
            trend_by_isin: dict[str, dict[str, Any]] = {}
            try:
                CompanyMetricHistory.__table__.create(session.get_bind(), checkfirst=True)
                hist_map: dict[str, list[dict[str, Any]]] = {}
                for hr in session.scalars(select(CompanyMetricHistory).where(CompanyMetricHistory.isin.in_(fetch_isins))):
                    try:
                        mp = json.loads(hr.metrics_json)
                    except ValueError:
                        continue
                    if isinstance(mp, dict):
                        hist_map.setdefault(hr.isin.upper(), []).append({
                            "period_type": hr.period_type,
                            "period_end": hr.period_end,
                            "published_at": hr.published_at or hr.period_end,
                            "metrics": mp,
                        })
                for h_isin, h_rows in hist_map.items():
                    q_meta = quant_by_isin.get(h_isin, {})
                    t_res = analyze_execution_trend(
                        h_rows,
                        pe_ratio=q_meta.get("pe_ratio"),
                        debt_to_equity=q_meta.get("debt_to_equity"),
                    )
                    trend_by_isin[h_isin] = t_res.to_dict()
            except Exception:
                trend_by_isin = {}

            def _graph_runner(
                c_isin: str,
                c_name: str,
                c_sector: str,
                macro_ctx: str,
                c_quant: dict[str, Any] | None = None,
            ) -> dict[str, Any]:
                entry = master.get(c_isin, {})
                c_sub = entry.get("sub_sector", "")
                qp = sub_pulses.get(c_sub) or sec_pulses.get(c_sector)
                qp_str = f"{qp.pulse_label} ({qp.execution_pulse_score:+.1f}) — {qp.citation}" if qp else ""
                sv = survey_map.get(c_sector)
                sv_str = (
                    f"EconSurvey {sv.latest_year} (n={sv.record_count}): thrust={sv.net_thrust_pct:+.0f}%, sentiment={sv.sentiment_score:+.1f}"
                    if sv else ""
                )
                return _default_co_web(
                    c_isin,
                    c_name,
                    c_sector,
                    macro_ctx,
                    sub_sector=c_sub,
                    value_chain_role=entry.get("value_chain_role", ""),
                    archetype=entry.get("archetype", ""),
                    indexed_metrics=c_quant,
                    claims=claims,
                    house_thesis=theses.get(c_sector),
                    analyst_config=analyst_cfg,
                    symbol=entry.get("symbol", ""),
                    quant_pulse_summary=qp_str,
                    survey_summary=sv_str,
                    execution_trend=trend_by_isin.get(c_isin.upper()),
                )

            resolved_web_fn = _graph_runner
        else:
            def _custom_runner(
                c_isin: str,
                c_name: str,
                c_sector: str,
                macro_ctx: str,
                c_quant: dict[str, Any] | None = None,
            ) -> dict[str, Any]:
                return web_fn(c_isin, c_name, c_sector, macro_ctx)

            resolved_web_fn = _custom_runner

        fetched: dict[str, dict[str, Any]] = {}
        with ThreadPoolExecutor(max_workers=max(1, min(max_workers, len(to_fetch)))) as pool:
            futs = {
                pool.submit(resolved_web_fn, isin, name, sector, global_macro_brief, quant_row): (isin, name, sector, quant_row)
                for isin, name, sector, quant_row in to_fetch
            }
            for fut in as_completed(futs):
                isin, name, sector, quant_row = futs[fut]
                master_entry = master.get(isin, {})
                meta = {
                    "isin": isin,
                    "name": name,
                    "sector": sector,
                    "archetype": master_entry.get("archetype") or default_archetype_for_sector(sector),
                    "sub_sector": master_entry.get("sub_sector") or "",
                    "value_chain_role": master_entry.get("value_chain_role") or "",
                }
                try:
                    raw_payload = fut.result()
                    scored = merge_company_quant_and_qual(
                        quant_row,
                        raw_payload,
                        fallback_meta=meta,
                        web_confidence_factor=web_confidence_factor,
                    )
                    fetched[isin] = scored
                except Exception as exc:
                    log.warning("Company web research failed for %s (%s): %s", name, isin, exc)
                    # Graceful fallback to indexed quantitative metrics if web fails
                    if quant_row is not None:
                        results[isin] = merge_company_quant_and_qual(quant_row, None, fallback_meta=meta)

        for isin, scored in fetched.items():
            upsert_company_qualitative(session, scored)
            _write_cache(session, f"company:{isin}", "company", str(scored.get("provenance") or "web"), scored)
            results[isin] = scored

    return results
