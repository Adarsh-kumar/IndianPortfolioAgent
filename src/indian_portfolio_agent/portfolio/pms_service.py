"""
PMS orchestration service: profile, watchlist, grounding imports, and unified
macro -> sector -> company -> growth-alignment runs.
"""
from __future__ import annotations

import asyncio
import json
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from indian_portfolio_agent.api import schemas
from indian_portfolio_agent.db.models import (
    CompanyMetric,
    CompanyMetricHistory,
    Holding,
    HoldingSleeve,
    MacroIndicator,
    PortfolioProfile,
    Security,
    WatchlistItem,
)
from indian_portfolio_agent.portfolio.allocation import (
    DEFAULT_MIN_ANALYSIS_INR,
    GROWTH_TARGETS,
    TARGET_MAX_ACTIVE_HOLDINGS,
    UNMAPPED_SECTOR,
    StrategyProfile,
)
from indian_portfolio_agent.portfolio.grounding import (
    parse_company_metrics_upload,
    parse_macro_indicators_upload,
)
from indian_portfolio_agent.portfolio.growth_alignment import (
    CompanyView,
    GrowthAlignmentOut,
    GrowthHoldingIn,
    WatchlistCandidate,
    evaluate_growth_portfolio,
    is_tracking_position,
)
from indian_portfolio_agent.portfolio.service import list_snapshots, snapshot_out
from indian_portfolio_agent.portfolio.sleeves import SectorView, is_fund, load_sector_views
from indian_portfolio_agent.analysis.policy_claims import (
    load_house_policy_theses,
    load_policy_claims,
    score_sector_policy,
)
from indian_portfolio_agent.analysis.sector_matrix import derive_sector_views
from indian_portfolio_agent.analysis.sector_quant_pulse import load_sector_quant_pulses
from indian_portfolio_agent.analysis.survey_sentiment import load_survey_sentiment
from indian_portfolio_agent.analysis.trend_patterns import analyze_execution_trend
from indian_portfolio_agent.retrieve.providers import (
    CompanyWebFn,
    MacroWebFn,
    resolve_company_scorecards,
    resolve_global_macro,
)
from indian_portfolio_agent.store.paths import get_paths


def _profile_to_schema(row: PortfolioProfile | None, user_id: str) -> schemas.ProfileOut:
    if row is None:
        return schemas.ProfileOut(
            risk_band="medium",
            external_values={},
            min_analysis_inr=DEFAULT_MIN_ANALYSIS_INR,
            target_max_active_holdings=TARGET_MAX_ACTIVE_HOLDINGS,
        )
    try:
        ext = json.loads(row.external_values_json)
        if not isinstance(ext, dict):
            ext = {}
    except ValueError:
        ext = {}
    return schemas.ProfileOut(
        risk_band=row.risk_band if row.risk_band in GROWTH_TARGETS else "medium",
        external_values={str(k): float(v) for k, v in ext.items()},
        min_analysis_inr=float(row.min_analysis_inr),
        target_max_active_holdings=int(row.target_max_active_holdings),
    )


def get_profile(session: Session, user_id: str) -> schemas.ProfileOut:
    return _profile_to_schema(session.get(PortfolioProfile, user_id), user_id)


def save_profile(session: Session, user_id: str, body: schemas.ProfileIn) -> schemas.ProfileOut:
    row = session.get(PortfolioProfile, user_id)
    ext_json = json.dumps({str(k): float(v) for k, v in body.external_values.items()})
    if row is None:
        row = PortfolioProfile(
            user_id=user_id,
            risk_band=body.risk_band,
            external_values_json=ext_json,
            min_analysis_inr=body.min_analysis_inr,
            target_max_active_holdings=body.target_max_active_holdings,
        )
        session.add(row)
    else:
        row.risk_band = body.risk_band
        row.external_values_json = ext_json
        row.min_analysis_inr = body.min_analysis_inr
        row.target_max_active_holdings = body.target_max_active_holdings
    session.commit()
    return _profile_to_schema(row, user_id)


def list_watchlist(session: Session, user_id: str) -> list[schemas.WatchlistOut]:
    rows = list(session.scalars(
        select(WatchlistItem).where(WatchlistItem.user_id == user_id).order_by(WatchlistItem.id.desc())
    ))
    return [
        schemas.WatchlistOut(
            isin=r.isin, name=r.name, sector=r.canonical_sector,
            target_sleeve=r.target_sleeve, note=r.note, created_at=r.created_at,
        )
        for r in rows
    ]


def upsert_watchlist_item(
    session: Session, user_id: str, body: schemas.WatchlistIn
) -> schemas.WatchlistOut:
    isin = body.isin.strip().upper()
    row = session.scalar(
        select(WatchlistItem).where(WatchlistItem.user_id == user_id, WatchlistItem.isin == isin)
    )
    if row is None:
        row = WatchlistItem(
            user_id=user_id, isin=isin, name=body.name.strip(),
            canonical_sector=body.sector, target_sleeve=body.target_sleeve, note=body.note,
        )
        session.add(row)
    else:
        row.name = body.name.strip()
        row.canonical_sector = body.sector
        row.target_sleeve = body.target_sleeve
        row.note = body.note
    session.commit()
    session.refresh(row)
    return schemas.WatchlistOut(
        isin=row.isin, name=row.name, sector=row.canonical_sector,
        target_sleeve=row.target_sleeve, note=row.note, created_at=row.created_at,
    )


def delete_watchlist_item(session: Session, user_id: str, isin: str) -> bool:
    row = session.scalar(
        select(WatchlistItem).where(WatchlistItem.user_id == user_id, WatchlistItem.isin == isin.upper())
    )
    if row is None:
        return False
    session.delete(row)
    session.commit()
    return True


def import_company_history_rows(
    session: Session, rows: list[dict[str, Any]], *, source: str = "yfinance_pilot"
) -> int:
    """Upsert multi-period quarterly/annual/technical observations into CompanyMetricHistory."""
    if not rows:
        return 0
    CompanyMetricHistory.__table__.create(session.get_bind(), checkfirst=True)
    now = datetime.now(UTC)
    count = 0
    for r in rows:
        isin = str(r.get("isin") or "").strip().upper()
        p_type = str(r.get("period_type") or "").strip().lower()
        p_end = str(r.get("period_end") or "").strip()
        if not isin or p_type not in {"quarterly", "annual", "technical"} or not p_end:
            continue
        pub_at = str(r.get("published_at") or p_end).strip()
        rec_source = str(r.get("source") or source).strip()
        metrics_payload = r.get("metrics") if isinstance(r.get("metrics"), dict) else {}
        encoded = json.dumps(metrics_payload)

        existing = session.scalar(
            select(CompanyMetricHistory).where(
                CompanyMetricHistory.isin == isin,
                CompanyMetricHistory.period_type == p_type,
                CompanyMetricHistory.period_end == p_end,
            )
        )
        if existing is None:
            session.add(CompanyMetricHistory(
                isin=isin,
                period_type=p_type,
                period_end=p_end,
                published_at=pub_at,
                source=rec_source,
                metrics_json=encoded,
            ))
        else:
            existing.published_at = pub_at
            existing.source = rec_source
            existing.metrics_json = encoded
            existing.updated_at = now
        count += 1
    return count


def import_company_metric_rows(
    session: Session, rows: list[dict[str, Any]], *, source: str = "csv_import"
) -> schemas.GroundingImportResult:
    now = datetime.now(UTC)
    history_batch: list[dict[str, Any]] = []
    for raw_r in rows:
        r = dict(raw_r)
        isin = str(r["isin"]).strip().upper()
        r["isin"] = isin
        hist_items = r.pop("history_records", None)
        if isinstance(hist_items, list):
            for h in hist_items:
                if isinstance(h, dict):
                    history_batch.append({"isin": isin, **h})
        name = str(r.get("name") or isin).strip()
        as_of = str(r.get("as_of_date") or now.date().isoformat())
        encoded = json.dumps(r)
        existing = session.get(CompanyMetric, isin)
        if existing is None:
            session.add(CompanyMetric(
                isin=isin, name=name, source=source, as_of_date=as_of, metrics_json=encoded
            ))
        else:
            existing.name = name
            existing.source = source
            existing.as_of_date = as_of
            existing.metrics_json = encoded
            existing.updated_at = now
    if history_batch:
        import_company_history_rows(session, history_batch, source=source)
    session.commit()
    return schemas.GroundingImportResult(imported_count=len(rows), kind="company_metrics")


def import_company_metrics(
    session: Session, raw_bytes: bytes, filename: str = ""
) -> schemas.GroundingImportResult:
    rows = parse_company_metrics_upload(raw_bytes, filename)
    return import_company_metric_rows(session, rows, source="csv_import")


def import_macro_indicators(
    session: Session, raw_bytes: bytes, filename: str = ""
) -> schemas.GroundingImportResult:
    rows = parse_macro_indicators_upload(raw_bytes, filename)
    for r in rows:
        existing = session.scalar(
            select(MacroIndicator).where(
                MacroIndicator.series_id == r["series_id"],
                MacroIndicator.market == r["market"],
                MacroIndicator.obs_date == r["obs_date"],
            )
        )
        if existing is None:
            session.add(MacroIndicator(**r))
        else:
            existing.published_at = r["published_at"]
            existing.value = r["value"]
            existing.unit = r["unit"]
            existing.source = r["source"]
    session.commit()
    return schemas.GroundingImportResult(imported_count=len(rows), kind="macro_indicators")


def _to_company_views(scorecards: dict[str, dict[str, Any]]) -> dict[str, CompanyView]:
    out: dict[str, CompanyView] = {}
    for isin, sc in scorecards.items():
        dims = sc.get("dimensions") or {}
        garp = int((dims.get("garp_valuation") or {}).get("score", 1))
        exp = sc.get("macro_exposure") or {}
        out[isin] = CompanyView(
            isin=isin,
            company_stage=int(sc.get("company_stage", 0)),
            learning_score=float(sc.get("learning_score", 0.0)),
            garp_score=garp,
            company_cap_pct=float(sc.get("company_cap_pct", 0.0)),
            broken_link_flags=tuple(sc.get("broken_link_flags") or ()),
            macro_clusters=tuple(exp.get("macro_clusters") or ()),
            provenance=str(sc.get("provenance") or "web"),
        )
    return out


def _alignment_to_schema(out: GrowthAlignmentOut) -> schemas.GrowthAlignmentSchema:
    return schemas.GrowthAlignmentSchema(
        risk_band=out.risk_band,
        total_value=out.total_value,
        active_direct_count=out.active_direct_count,
        sprawl_over_limit=out.sprawl_over_limit,
        contra_ceiling_breached=out.contra_ceiling_breached,
        contra_actual_pct=out.contra_actual_pct,
        sleeves=[schemas.GrowthSleeveOut(**asdict(r)) for r in out.sleeves],
        tracking_holdings=out.tracking_holdings,
        tail_holdings=out.tail_holdings,
        position_flags=[schemas.GrowthPositionFlagOut(**asdict(f)) for f in out.position_flags],
        loser_triage=[
            schemas.LoserTriageOut(
                isin=x.isin, name=x.name, sector=x.sector, sleeve=x.sleeve,
                weight_pct=x.weight_pct, unrealised_pnl_pct=x.unrealised_pnl_pct,
                unrealised_pnl=x.unrealised_pnl, reasons=list(x.reasons),
            )
            for x in out.loser_triage
        ],
        factor_clusters=[schemas.FactorClusterOut(**asdict(c)) for c in out.factor_clusters],
        deployment_ideas=[schemas.DeploymentIdeaOut(**asdict(d)) for d in out.deployment_ideas],
        effective_holdings=out.effective_holdings,
        effective_sectors=out.effective_sectors,
        actions=out.actions,
    )


def _macro_to_schema(snap, assessment) -> schemas.GlobalMacroOut:
    indicators: list[schemas.MacroIndicatorOut] = []
    field_labels = [
        ("us_10y_yield_pct", "US 10Y Treasury Yield", "US", "%"),
        ("in_10y_yield_pct", "India 10Y G-Sec Yield", "IN", "%"),
        ("fed_funds_rate_pct", "Fed Funds Rate", "US", "%"),
        ("rbi_repo_rate_pct", "RBI Repo Rate", "IN", "%"),
        ("india_cpi_yoy_pct", "India CPI YoY", "IN", "%"),
        ("dxy_index", "US Dollar Index (DXY)", "US", "idx"),
        ("usd_inr", "USD / INR", "IN", "INR"),
        ("usd_inr_yoy_pct", "USD/INR YoY %", "IN", "%"),
        ("us_hy_oas_bps", "US HY Credit Spread (OAS)", "US", "bps"),
        ("net_fpi_equity_90d_inr_cr", "90d Net FPI Equity (IN)", "IN", "INR Cr"),
        ("india_credit_growth_yoy_pct", "India Bank Credit YoY", "IN", "%"),
        ("india_mfg_pmi", "India Mfg PMI", "IN", "idx"),
        ("union_capex_ytd_yoy_pct", "Union Capex YTD YoY", "IN", "%"),
        ("brent_crude_usd", "Brent Crude", "GLOBAL", "USD/bbl"),
        ("china_ppi_yoy_pct", "China PPI YoY", "CHINA", "%"),
        ("usd_cny", "USD / CNY", "CHINA", "CNY"),
        ("us_ism_mfg_pmi", "US ISM Mfg PMI", "US", "idx"),
    ]
    for attr, label, market, unit in field_labels:
        pt = getattr(snap, attr, None)
        if pt is not None:
            indicators.append(schemas.MacroIndicatorOut(
                series_id=attr, label=label, market=market, value=pt.value,
                unit=unit, as_of=pt.as_of or snap.as_of_date,
                provenance=pt.provenance, source_ref=pt.source_ref,
            ))
    return schemas.GlobalMacroOut(
        as_of_date=assessment.as_of_date,
        in_us_10y_spread_bps=assessment.in_us_10y_spread_bps,
        rates_carry_regime=assessment.rates_carry_regime,
        liquidity_flow_regime=assessment.liquidity_flow_regime,
        domestic_growth_credit=assessment.domestic_growth_credit,
        china_supply_commodity=assessment.china_supply_commodity,
        alerts=list(assessment.alerts),
        provenance_counts=assessment.provenance_counts,
        indicators=indicators,
        india_policy_notes=list(snap.india_policy_notes),
        us_policy_notes=list(snap.us_policy_notes),
        china_policy_notes=list(snap.china_policy_notes),
    )


def get_macro_view(
    session: Session,
    *,
    allow_web: bool = False,
    force_refresh: bool = False,
    macro_web_fn: MacroWebFn | None = None,
) -> schemas.GlobalMacroOut:
    snap, assessment, _ = resolve_global_macro(
        session, allow_web=allow_web, force_refresh=force_refresh, web_fn=macro_web_fn
    )
    return _macro_to_schema(snap, assessment)


def _load_holding_inputs(
    session: Session, user_id: str, snap_id: int
) -> tuple[list[GrowthHoldingIn], list[WatchlistCandidate]]:
    rows = list(session.scalars(select(Holding).where(Holding.snapshot_id == snap_id)))
    isins = [h.isin for h in rows]
    securities = {s.isin: s for s in session.scalars(select(Security).where(Security.isin.in_(isins)))}
    manual = {
        r.isin: r.sleeve for r in session.scalars(
            select(HoldingSleeve).where(HoldingSleeve.user_id == user_id, HoldingSleeve.isin.in_(isins))
        )
    }
    holdings = [
        GrowthHoldingIn(
            isin=h.isin,
            name=h.name,
            sector=securities[h.isin].canonical_sector if h.isin in securities else UNMAPPED_SECTOR,
            value=h.closing_value,
            buy_value=h.buy_value,
            manual_sleeve=manual.get(h.isin),
        )
        for h in rows
    ]
    watch_rows = list(session.scalars(select(WatchlistItem).where(WatchlistItem.user_id == user_id)))
    watchlist = [
        WatchlistCandidate(
            isin=w.isin, name=w.name, sector=w.canonical_sector, target_sleeve=w.target_sleeve
        )
        for w in watch_rows
    ]
    return holdings, watchlist


def _calibrated_sector_views(
    macro_snap,
    assessment,
    *,
    data_dir: Path | None = None,
    overrides: dict[str, SectorView] | None = None,
) -> dict[str, SectorView]:
    d_dir = data_dir or get_paths().data_dir
    surveys = load_survey_sentiment(d_dir / "economic_survey_sentiment.yaml")
    theses = load_house_policy_theses(d_dir / "house_policy_thesis.yaml")
    claims = load_policy_claims(d_dir / "policy_claims.yaml")
    sec_pulses, _ = load_sector_quant_pulses(d_dir / "india_sector_quant.yaml")
    as_of_str = assessment.as_of_date or datetime.now(UTC).date().isoformat()

    base = derive_sector_views(
        macro_snap,
        assessment,
        overrides=overrides,
        survey_sentiments=surveys,
    )
    return {
        sec: score_sector_policy(
            sec,
            claims,
            theses.get(sec),
            sv,
            as_of_date=as_of_str,
            survey_sentiment=surveys.get(sec),
            quant_pulse=sec_pulses.get(sec),
        )
        for sec, sv in base.items()
    }


def _attach_execution_trends(session: Session, scorecards: dict[str, dict[str, Any]], as_of_date: str) -> None:
    isins = list(scorecards)
    if not isins:
        return
    try:
        CompanyMetricHistory.__table__.create(session.get_bind(), checkfirst=True)
        hist_by_isin: dict[str, list[dict[str, Any]]] = {}
        for hr in session.scalars(select(CompanyMetricHistory).where(CompanyMetricHistory.isin.in_(isins))):
            try:
                mp = json.loads(hr.metrics_json)
            except ValueError:
                continue
            if isinstance(mp, dict):
                hist_by_isin.setdefault(hr.isin.upper(), []).append({
                    "period_type": hr.period_type,
                    "period_end": hr.period_end,
                    "published_at": hr.published_at or hr.period_end,
                    "metrics": mp,
                })
        for isin, sc in scorecards.items():
            rows = hist_by_isin.get(isin.upper(), [])
            if rows and "execution_trend" not in sc:
                fr = sc.get("financial_ratios") or sc.get("raw_metrics") or {}
                sc["execution_trend"] = analyze_execution_trend(
                    rows,
                    as_of_date=as_of_date,
                    pe_ratio=fr.get("pe_ratio") if isinstance(fr, dict) else None,
                    debt_to_equity=fr.get("debt_to_equity") if isinstance(fr, dict) else None,
                ).to_dict()
    except Exception:
        pass


def get_growth_alignment(
    session: Session,
    user_id: str,
    outputs_dir: Path,
    *,
    snapshot_id: int | None = None,
    data_dir: Path | None = None,
) -> schemas.PortfolioAnalysisOut | None:
    """Instant PMS alignment report using calibrated snapshot macro/policy/quant + merged scorecards."""
    snaps = list_snapshots(session, user_id)
    if not snaps:
        return None
    snap = next((s for s in snaps if s.id == snapshot_id), None) if snapshot_id else snaps[0]
    if snap is None:
        return None

    prof_schema = get_profile(session, user_id)
    profile = StrategyProfile(
        risk_band=prof_schema.risk_band,
        min_analysis_inr=prof_schema.min_analysis_inr,
        target_max_active_holdings=prof_schema.target_max_active_holdings,
    )
    holdings, watchlist = _load_holding_inputs(session, user_id, snap.id)
    if not holdings:
        return None

    macro_snap, assessment, _ = resolve_global_macro(session, allow_web=False)
    macro_out = _macro_to_schema(macro_snap, assessment)
    sector_views = _calibrated_sector_views(macro_snap, assessment, data_dir=data_dir)
    active_companies = [
        (h.isin, h.name, h.sector)
        for h in holdings
        if not is_tracking_position(h.value, h.buy_value, profile.min_analysis_inr)
        and not is_fund(h.name, h.isin)
    ] + [(w.isin, w.name, w.sector) for w in watchlist]

    scorecards = resolve_company_scorecards(
        session, active_companies, allow_web=False
    )
    _attach_execution_trends(session, scorecards, assessment.as_of_date)
    alignment = evaluate_growth_portfolio(
        holdings,
        sector_views,
        _to_company_views(scorecards),
        external=prof_schema.external_values,
        watchlist=watchlist,
        profile=profile,
    )
    return schemas.PortfolioAnalysisOut(
        run_id=None,
        artifact_path=None,
        snapshot=snapshot_out(session, snap),
        macro=macro_out,
        alignment=_alignment_to_schema(alignment),
        company_scorecards=scorecards,
        sector_views={
            k: {
                "sector": v.sector, "stage": v.stage, "rating": v.rating,
                "confidence": v.confidence, "max_position_pct": v.max_position_pct,
                "axis_regime": v.axis_regime, "net_macro_score": v.net_macro_score,
                "headwind_axes": list(v.headwind_axes), "run_id": v.run_id,
                "structural_theme": v.structural_theme,
                "structural_score": v.structural_score,
                "policy_citations": list(v.policy_citations),
            }
            for k, v in sector_views.items() if v.stage is not None
        },
    )


def analyse_portfolio(
    session: Session,
    user_id: str,
    outputs_dir: Path,
    body: schemas.AnalysePortfolioIn,
    *,
    snapshot_id: int | None = None,
    macro_web_fn: MacroWebFn | None = None,
    company_web_fn: CompanyWebFn | None = None,
    sector_runner=None,
    data_dir: Path | None = None,
) -> schemas.PortfolioAnalysisOut | None:
    """Full orchestrated Level 1 -> Level 2 -> Level 3 -> Portfolio Alignment run."""
    snaps = list_snapshots(session, user_id)
    if not snaps:
        return None
    snap = next((s for s in snaps if s.id == snapshot_id), None) if snapshot_id else snaps[0]
    if snap is None:
        return None

    prof_schema = get_profile(session, user_id)
    profile = StrategyProfile(
        risk_band=body.risk_band or prof_schema.risk_band,
        min_analysis_inr=body.min_analysis_inr or prof_schema.min_analysis_inr,
        target_max_active_holdings=prof_schema.target_max_active_holdings,
    )
    external = body.external_values if body.external_values is not None else prof_schema.external_values
    holdings, watchlist = _load_holding_inputs(session, user_id, snap.id)

    # 1. Level 1: Global Macro Brief (IN + US + China)
    macro_snap, assessment, macro_brief = resolve_global_macro(
        session,
        allow_web=body.allow_web,
        force_refresh=body.force_refresh,
        web_fn=macro_web_fn,
    )
    session.commit()

    # 2. Level 2: Calibrated Sectors (+ optional explicit sector_runner override)
    active_holdings = [
        h for h in holdings
        if not is_tracking_position(h.value, h.buy_value, profile.min_analysis_inr)
        and not is_fund(h.name, h.isin)
    ]
    held_sectors = sorted({
        s for s in ([h.sector for h in active_holdings] + [w.sector for w in watchlist])
        if s and s != UNMAPPED_SECTOR
    })
    sector_views = _calibrated_sector_views(macro_snap, assessment, data_dir=data_dir)
    if body.run_sector_analysis and held_sectors:
        if sector_runner is None:
            from indian_portfolio_agent.graph.workflow import run_research
            asyncio.run(run_research(
                sector_universe=held_sectors,
                risk_band=profile.risk_band,
                allow_web=body.allow_web,
                global_macro_brief=macro_brief,
            ))
        else:
            sector_runner(held_sectors, profile.risk_band, body.allow_web, macro_brief)
        explicit_overrides = load_sector_views(outputs_dir)
        sector_views = _calibrated_sector_views(
            macro_snap, assessment, data_dir=data_dir, overrides=explicit_overrides or None
        )

    # 3. Level 3: Company Scorecards (active >= floor + watchlist; merges Quant + Qual)
    targets = [(h.isin, h.name, h.sector) for h in active_holdings] + [
        (w.isin, w.name, w.sector) for w in watchlist
    ]
    scorecards = resolve_company_scorecards(
        session,
        targets,
        global_macro_brief=macro_brief,
        allow_web=body.allow_web and body.run_company_analysis,
        force_refresh=body.force_refresh,
        web_fn=company_web_fn,
    )
    _attach_execution_trends(session, scorecards, assessment.as_of_date)
    session.commit()

    # 4. Pure Growth Alignment
    alignment = evaluate_growth_portfolio(
        holdings,
        sector_views,
        _to_company_views(scorecards),
        external=external,
        watchlist=watchlist,
        profile=profile,
    )

    run_id = f"PORTFOLIO-RUN-{datetime.now().strftime('%Y%m%d%H%M%S')}"
    outputs_dir.mkdir(parents=True, exist_ok=True)
    out_file = outputs_dir / f"{run_id}.json"

    macro_out = _macro_to_schema(macro_snap, assessment)
    result = schemas.PortfolioAnalysisOut(
        run_id=run_id,
        artifact_path=str(out_file),
        snapshot=snapshot_out(session, snap),
        macro=macro_out,
        alignment=_alignment_to_schema(alignment),
        company_scorecards=scorecards,
        sector_views={
            k: {
                "sector": v.sector, "stage": v.stage, "rating": v.rating,
                "confidence": v.confidence, "max_position_pct": v.max_position_pct,
                "axis_regime": v.axis_regime, "net_macro_score": v.net_macro_score,
                "headwind_axes": list(v.headwind_axes), "run_id": v.run_id,
                "structural_theme": v.structural_theme,
                "structural_score": v.structural_score,
                "policy_citations": list(v.policy_citations),
            }
            for k, v in sector_views.items() if v.stage is not None
        },
    )
    out_file.write_text(result.model_dump_json(indent=2), encoding="utf-8")
    return result
