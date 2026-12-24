"""
Official macro time-series fetchers & parsers (FRED CSV/JSON + structured series specs).

Phase 1 Increment 1B (docs/b2b_macro_diagnostic_prd.md):
Pulls US yields, Fed funds, US HY OAS spreads, Brent crude, broad Dollar index,
USD/INR, and USD/CNY directly from public FRED endpoints without LLM guessing.
"""
from __future__ import annotations

import csv
import io
import logging
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any

from indian_portfolio_agent.acquire.http import PoliteClient

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class FredSeriesSpec:
    series_id: str        # canonical app series_id (e.g. "us_10y_yield_pct")
    fred_code: str        # FRED code (e.g. "DGS10")
    market: str           # "US" | "IN" | "CHINA" | "GLOBAL"
    unit: str             # "%", "bps", "USD/bbl", "idx", "INR", "CNY"
    scale: float = 1.0    # BAMLH0A0HYM2 is in % points -> multiply by 100 for bps
    cadence: str = "daily"


FRED_SERIES: tuple[FredSeriesSpec, ...] = (
    FredSeriesSpec("us_10y_yield_pct", "DGS10", "US", "%"),
    FredSeriesSpec("fed_funds_rate_pct", "FEDFUNDS", "US", "%", cadence="monthly"),
    FredSeriesSpec("us_hy_oas_bps", "BAMLH0A0HYM2", "US", "bps", scale=100.0),
    FredSeriesSpec("brent_crude_usd", "DCOILBRENTEU", "GLOBAL", "USD/bbl"),
    FredSeriesSpec("dxy_index", "DTWEXBGS", "US", "idx"),
    FredSeriesSpec("usd_inr", "DEXINUS", "IN", "INR"),
    FredSeriesSpec("usd_cny", "DEXCHUS", "CHINA", "CNY"),
)


def parse_fred_csv(
    csv_text: str,
    spec: FredSeriesSpec,
    *,
    lookback_limit: int = 400,
) -> list[dict[str, Any]]:
    """Parse FRED ``fredgraph.csv`` output into normalized ``MacroIndicator`` rows."""
    cleaned = csv_text.strip()
    if not cleaned:
        return []
    reader = csv.reader(io.StringIO(cleaned))
    header = next(reader, None)
    if not header or len(header) < 2:
        return []

    rows: list[dict[str, Any]] = []
    for rec in reader:
        if len(rec) < 2:
            continue
        obs_date = rec[0].strip()
        raw_val = rec[1].strip()
        if not obs_date or not raw_val or raw_val == ".":
            continue
        try:
            val = round(float(raw_val) * spec.scale, 4)
        except ValueError:
            continue
        rows.append({
            "series_id": spec.series_id,
            "market": spec.market,
            "obs_date": obs_date,
            "published_at": obs_date,
            "value": val,
            "unit": spec.unit,
            "source": f"FRED:{spec.fred_code}",
        })

    if lookback_limit > 0 and len(rows) > lookback_limit:
        rows = rows[-lookback_limit:]
    return rows


def derive_yoy_pct_row(
    observations: list[dict[str, Any]],
    *,
    target_series_id: str,
    market: str,
    source: str,
) -> dict[str, Any] | None:
    """Compute latest YoY % change from daily/monthly level series (~365d back)."""
    if len(observations) < 2:
        return None
    ordered = sorted(observations, key=lambda r: r["obs_date"])
    latest = ordered[-1]
    try:
        latest_dt = date.fromisoformat(latest["obs_date"])
    except ValueError:
        return None

    target_dt = (latest_dt - timedelta(days=365)).isoformat()
    # Pick closest observation on or before target_dt (or first available within 320..400d)
    candidates = [r for r in ordered if r["obs_date"] <= target_dt]
    base = candidates[-1] if candidates else None
    if base is None or float(base["value"]) == 0.0:
        return None

    try:
        base_dt = date.fromisoformat(base["obs_date"])
    except ValueError:
        return None
    gap_days = (latest_dt - base_dt).days
    if gap_days < 300 or gap_days > 430:
        return None

    pct = round((float(latest["value"]) / float(base["value"]) - 1.0) * 100.0, 2)
    return {
        "series_id": target_series_id,
        "market": market,
        "obs_date": latest["obs_date"],
        "published_at": latest["obs_date"],
        "value": pct,
        "unit": "%",
        "source": source,
    }


def fetch_fred_series(
    *,
    client: PoliteClient | None = None,
    specs: tuple[FredSeriesSpec, ...] = FRED_SERIES,
    start_date: str | None = None,
) -> list[dict[str, Any]]:
    """Fetch public FRED ``fredgraph.csv`` observations for configured macro series."""
    http = client or PoliteClient(min_delay=0.5, timeout=30)
    since = start_date or (date.today() - timedelta(days=450)).isoformat()
    all_rows: list[dict[str, Any]] = []
    usd_inr_obs: list[dict[str, Any]] = []

    for spec in specs:
        url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={spec.fred_code}&cosd={since}"
        try:
            text = http.get_text(url)
            parsed = parse_fred_csv(text, spec)
            if parsed:
                all_rows.append(parsed[-1])
                if spec.series_id == "usd_inr":
                    usd_inr_obs = parsed
        except Exception as exc:
            log.warning("FRED fetch failed for %s (%s): %s", spec.series_id, spec.fred_code, exc)

    if usd_inr_obs:
        yoy_row = derive_yoy_pct_row(
            usd_inr_obs,
            target_series_id="usd_inr_yoy_pct",
            market="IN",
            source="FRED:DEXINUS_YOY",
        )
        if yoy_row is not None:
            all_rows.append(yoy_row)

    return all_rows


_MARKET_MACRO_TICKERS: tuple[tuple[str, str, str, str], ...] = (
    ("us_10y_yield_pct", "^TNX", "US", "%"),
    ("brent_crude_usd", "BZ=F", "GLOBAL", "USD/bbl"),
    ("dxy_index", "DX-Y.NYB", "US", "idx"),
    ("usd_inr", "INR=X", "IN", "INR"),
    ("usd_cny", "CNY=X", "CHINA", "CNY"),
)


def fetch_market_macro_fallback(
    missing_ids: set[str] | frozenset[str],
) -> list[dict[str, Any]]:
    """Populate daily market macro series via ``yfinance`` when FRED throttles."""
    needed = {s for s in missing_ids if s in {x[0] for x in _MARKET_MACRO_TICKERS} or s == "usd_inr_yoy_pct"}
    if not needed:
        return []

    import yfinance as yf

    rows: list[dict[str, Any]] = []
    for series_id, symbol, market, unit in _MARKET_MACRO_TICKERS:
        if series_id not in needed and not (series_id == "usd_inr" and "usd_inr_yoy_pct" in needed):
            continue
        try:
            hist = yf.Ticker(symbol).history(period="14mo")
            if hist is None or getattr(hist, "empty", True):
                continue
            closes = hist["Close"].dropna()
            if closes.empty:
                continue
            obs = [
                {
                    "series_id": series_id,
                    "market": market,
                    "obs_date": str(idx.date()),
                    "published_at": str(idx.date()),
                    "value": round(float(val), 4),
                    "unit": unit,
                    "source": f"YF:{symbol}",
                }
                for idx, val in closes.items()
            ]
            if series_id in needed:
                rows.append(obs[-1])
            if series_id == "usd_inr" and "usd_inr_yoy_pct" in needed:
                yoy = derive_yoy_pct_row(
                    obs, target_series_id="usd_inr_yoy_pct", market="IN", source="YF:INR=X_YOY"
                )
                if yoy is not None:
                    rows.append(yoy)
        except Exception as exc:
            log.warning("Market macro fallback failed for %s (%s): %s", series_id, symbol, exc)
    return rows
