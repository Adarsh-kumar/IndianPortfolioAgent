"""
Macro synchronization & freshness audit service (Phase 1 Increment 1B).

Imports official time-series rows into ``macro_indicators`` (idempotent upsert)
and verifies all 17 US + India + China macro indicators against staleness SLAs.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, date, datetime
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from indian_portfolio_agent.acquire.http import PoliteClient
from indian_portfolio_agent.acquire.sources.global_macro_releases import fetch_global_macro_releases
from indian_portfolio_agent.acquire.sources.india_macro import fetch_india_macro_series
from indian_portfolio_agent.acquire.sources.macro_feeds import (
    fetch_fred_series,
    fetch_market_macro_fallback,
)
from indian_portfolio_agent.db.models import MacroIndicator

# Expected cadence SLAs across the 17 global macro indicators
EXPECTED_MACRO_CADENCE_DAYS: dict[str, int] = {
    "us_10y_yield_pct": 10,
    "in_10y_yield_pct": 14,
    "fed_funds_rate_pct": 45,
    "rbi_repo_rate_pct": 65,
    "india_cpi_yoy_pct": 45,
    "dxy_index": 10,
    "usd_inr": 10,
    "usd_inr_yoy_pct": 10,
    "us_hy_oas_bps": 10,
    "net_fpi_equity_90d_inr_cr": 14,
    "india_credit_growth_yoy_pct": 65,
    "india_mfg_pmi": 45,
    "union_capex_ytd_yoy_pct": 65,
    "brent_crude_usd": 10,
    "china_ppi_yoy_pct": 45,
    "usd_cny": 10,
    "us_ism_mfg_pmi": 45,
}


@dataclass(frozen=True)
class MacroSyncResult:
    upserted_count: int
    series_ids: tuple[str, ...]


@dataclass(frozen=True)
class MacroFreshnessReport:
    as_of_date: str
    fresh_series: tuple[str, ...]
    stale_series: dict[str, int]      # series_id -> age_days
    missing_series: tuple[str, ...]
    total_expected: int

    @property
    def coverage_count(self) -> int:
        return len(self.fresh_series) + len(self.stale_series)


def upsert_macro_rows(session: Session, rows: list[dict[str, Any]]) -> MacroSyncResult:
    """Idempotently upsert normalized macro indicator rows into SQLite/Postgres."""
    seen: list[str] = []
    for r in rows:
        sid = str(r["series_id"]).strip()
        mkt = str(r["market"]).strip().upper()
        obs = str(r["obs_date"]).strip()
        existing = session.scalar(
            select(MacroIndicator).where(
                MacroIndicator.series_id == sid,
                MacroIndicator.market == mkt,
                MacroIndicator.obs_date == obs,
            )
        )
        if existing is None:
            session.add(MacroIndicator(
                series_id=sid,
                market=mkt,
                obs_date=obs,
                published_at=str(r.get("published_at") or obs),
                value=float(r["value"]),
                unit=str(r.get("unit") or ""),
                source=str(r.get("source") or "official"),
            ))
        else:
            existing.published_at = str(r.get("published_at") or obs)
            existing.value = float(r["value"])
            existing.unit = str(r.get("unit") or existing.unit)
            existing.source = str(r.get("source") or existing.source)
        seen.append(sid)
    session.flush()
    return MacroSyncResult(upserted_count=len(rows), series_ids=tuple(dict.fromkeys(seen)))


def sync_fred_macro_to_db(
    session: Session,
    *,
    client: PoliteClient | None = None,
    use_market_fallback: bool = True,
) -> MacroSyncResult:
    """Fetch public FRED series (+ optional yfinance market fallback) and upsert into DB."""
    rows = fetch_fred_series(client=client)
    got_ids = {r["series_id"] for r in rows}
    if use_market_fallback:
        wanted = {"us_10y_yield_pct", "brent_crude_usd", "dxy_index", "usd_inr", "usd_inr_yoy_pct", "usd_cny"}
        missing = wanted - got_ids
        if missing:
            rows.extend(fetch_market_macro_fallback(missing))
    res = upsert_macro_rows(session, rows)
    session.commit()
    return res


def sync_india_macro_to_db(
    session: Session,
    *,
    client: PoliteClient | None = None,
    as_of_date: str | None = None,
) -> MacroSyncResult:
    """Fetch official India RBI rates & MoSPI CPI series and upsert into DB."""
    rows = fetch_india_macro_series(client=client, as_of_date=as_of_date)
    res = upsert_macro_rows(session, rows)
    session.commit()
    return res


def sync_global_macro_releases_to_db(
    session: Session,
    *,
    client: PoliteClient | None = None,
    as_of_date: str | None = None,
) -> MacroSyncResult:
    """Fetch China PPI, India/US Mfg PMI, and NY Fed daily EFFR and upsert into DB."""
    rows = fetch_global_macro_releases(client=client, as_of_date=as_of_date)
    res = upsert_macro_rows(session, rows)
    session.commit()
    return res


def audit_macro_freshness(
    session: Session,
    *,
    as_of_date: str | None = None,
) -> MacroFreshnessReport:
    """Inspect ``macro_indicators`` against per-series freshness SLAs."""
    ref_str = as_of_date or datetime.now(UTC).date().isoformat()
    ref_dt = date.fromisoformat(ref_str)

    latest: dict[str, str] = {}
    for row in session.scalars(
        select(MacroIndicator).order_by(MacroIndicator.obs_date.desc(), MacroIndicator.id.desc())
    ):
        if row.series_id not in latest and row.obs_date <= ref_str:
            latest[row.series_id] = row.obs_date

    fresh: list[str] = []
    stale: dict[str, int] = {}
    missing: list[str] = []

    for sid, max_age in EXPECTED_MACRO_CADENCE_DAYS.items():
        obs = latest.get(sid)
        if not obs:
            missing.append(sid)
            continue
        try:
            age = (ref_dt - date.fromisoformat(obs)).days
        except ValueError:
            stale[sid] = 9999
            continue
        if age <= max_age:
            fresh.append(sid)
        else:
            stale[sid] = age

    return MacroFreshnessReport(
        as_of_date=ref_str,
        fresh_series=tuple(fresh),
        stale_series=stale,
        missing_series=tuple(missing),
        total_expected=len(EXPECTED_MACRO_CADENCE_DAYS),
    )
