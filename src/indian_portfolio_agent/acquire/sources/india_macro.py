"""
Official India sovereign rates & inflation fetchers (RBI homepage + MoSPI CPI).

Subtask 1 of Quantitative Official India Feeds:
Closes ``rbi_repo_rate_pct``, ``in_10y_yield_pct``, and ``india_cpi_yoy_pct`` in
``macro_indicators`` using deterministic parsing of official RBI HTML tables and
MoSPI eSankhyiki JSON/PIB releases (avoiding protected PDF hosts).
"""
from __future__ import annotations

import calendar
import json
import logging
import re
from collections.abc import Mapping
from datetime import UTC, date, datetime
from typing import Any

from bs4 import BeautifulSoup

from indian_portfolio_agent.acquire.http import PoliteClient
from indian_portfolio_agent.acquire.sources.macro_feeds import (
    FredSeriesSpec,
    parse_fred_csv,
)

log = logging.getLogger(__name__)

RBI_HOME_URL = "https://www.rbi.org.in/"
MOSPI_BASE_URL = "https://api.mospi.gov.in"
PIB_MOSPI_CPI_SEARCH_URLS = (
    "https://pib.gov.in/RssMain.aspx?ModId=6&Lang=1&Reg=3",
)

_AS_ON_RE = re.compile(r"as\s+on\s+([A-Za-z]+\s+\d{1,2},\s+\d{4})", re.I)
_GS_BOND_RE = re.compile(r"\d+(?:\.\d+)?%\s*GS\s*(\d{4})", re.I)
_PCT_RE = re.compile(r"(-?\d+(?:\.\d+)?)\s*%")

_MONTH_MAP: dict[str, int] = {
    "january": 1, "jan": 1,
    "february": 2, "feb": 2,
    "march": 3, "mar": 3,
    "april": 4, "apr": 4,
    "may": 5,
    "june": 6, "jun": 6,
    "july": 7, "jul": 7,
    "august": 8, "aug": 8,
    "september": 9, "sep": 9, "sept": 9,
    "october": 10, "oct": 10,
    "november": 11, "nov": 11,
    "december": 12, "dec": 12,
}


def _parse_date_text(raw: str) -> str:
    cleaned = re.sub(r"\s+", " ", raw).strip()
    for fmt in ("%B %d, %Y", "%b %d, %Y", "%d-%m-%Y", "%Y-%m-%d"):
        try:
            return datetime.strptime(cleaned, fmt).date().isoformat()
        except ValueError:
            continue
    return ""


def _month_end_iso(year: int, month_raw: str | int) -> str:
    if isinstance(month_raw, int) or str(month_raw).strip().isdigit():
        m = int(str(month_raw).strip())
    else:
        m = _MONTH_MAP.get(str(month_raw).strip().lower(), 0)
    if not (1 <= m <= 12):
        return ""
    last_day = calendar.monthrange(year, m)[1]
    return date(year, m, last_day).isoformat()


def _extract_pct(text: str) -> float | None:
    m = _PCT_RE.search(text)
    if not m:
        return None
    try:
        return round(float(m.group(1)), 4)
    except ValueError:
        return None


def parse_rbi_homepage_rates(
    html: str,
    *,
    fallback_date: str | None = None,
) -> list[dict[str, Any]]:
    """Extract ``rbi_repo_rate_pct`` and benchmark ``in_10y_yield_pct`` from RBI HTML."""
    if not html or not html.strip():
        return []
    soup = BeautifulSoup(html, "html.parser")
    today_iso = fallback_date or datetime.now(UTC).date().isoformat()

    # Detect official "as on <Month DD, YYYY>" caption attached to the G-Sec block.
    full_text = soup.get_text(" ", strip=True)
    as_on_iso = ""
    for m in _AS_ON_RE.finditer(full_text):
        parsed = _parse_date_text(m.group(1))
        if parsed:
            as_on_iso = parsed
            break
    obs_iso = as_on_iso or today_iso
    ref_year = int(obs_iso[:4])

    repo_rate: float | None = None
    gsec_candidates: list[tuple[int, float, str]] = []  # (|mat_year - (ref_year+10)|, yield, label)

    for tr in soup.find_all("tr"):
        cells = [td.get_text(" ", strip=True) for td in tr.find_all(["th", "td"])]
        if len(cells) < 2:
            continue
        label = cells[0]
        val_text = " ".join(cells[1:])

        if repo_rate is None and re.search(r"\bPolicy Repo Rate\b", label, re.I):
            pct = _extract_pct(val_text)
            if pct is not None:
                repo_rate = pct

        gs_match = _GS_BOND_RE.search(label)
        if gs_match:
            mat_year = int(gs_match.group(1))
            pct = _extract_pct(val_text)
            if pct is not None and 7 <= (mat_year - ref_year) <= 13:
                gsec_candidates.append((abs((mat_year - ref_year) - 10), pct, label.strip()))

    rows: list[dict[str, Any]] = []
    if repo_rate is not None:
        rows.append({
            "series_id": "rbi_repo_rate_pct",
            "market": "IN",
            "obs_date": obs_iso,
            "published_at": obs_iso,
            "value": round(float(repo_rate), 4),
            "unit": "%",
            "source": "RBI:CURRENT_RATES",
        })

    if gsec_candidates:
        gsec_candidates.sort(key=lambda item: item[0])
        _, yield_pct, bench_label = gsec_candidates[0]
        rows.append({
            "series_id": "in_10y_yield_pct",
            "market": "IN",
            "obs_date": obs_iso,
            "published_at": obs_iso,
            "value": round(float(yield_pct), 4),
            "unit": "%",
            "source": f"RBI:{bench_label}",
        })
    return rows


def _is_headline_general_cpi(row: Mapping[str, Any]) -> bool:
    state = str(row.get("state") or row.get("state_name") or "All India").strip().lower()
    if state and "all india" not in state:
        return False

    sector = str(row.get("sector") or row.get("sector_name") or "").strip().lower()
    if sector not in ("combined", "all india", "all", ""):
        return False

    desc_fields = " ".join(
        str(row.get(k) or "")
        for k in ("group", "subgroup", "division", "category", "description", "head")
    ).lower()
    if not desc_fields.strip():
        return False
    excluded = ("food", "miscellaneous", "fuel", "housing", "clothing", "education", "health", "transport")
    if any(tok in desc_fields for tok in excluded):
        return False
    return any(tok in desc_fields for tok in ("general", "all groups", "headline", "overall"))


def parse_mospi_cpi_payload(payload: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Parse MoSPI ``getCPIData`` or ``getCPIIndex`` JSON into ``india_cpi_yoy_pct`` rows."""
    records = payload.get("data")
    if not isinstance(records, list) or not records:
        return []

    rows_by_date: dict[str, dict[str, Any]] = {}
    for rec in records:
        if not isinstance(rec, Mapping) or not _is_headline_general_cpi(rec):
            continue
        raw_inf = (
            rec.get("inflation")
            if rec.get("inflation") not in (None, "", "-")
            else rec.get("yoy_inflation") or rec.get("inflation_rate")
        )
        if raw_inf in (None, "", "-"):
            continue
        try:
            inf_val = round(float(str(raw_inf).rstrip("%")), 4)
        except ValueError:
            continue
        try:
            yr = int(rec.get("year") or 0)
        except (TypeError, ValueError):
            continue
        month_val = rec.get("month") or rec.get("month_code") or ""
        obs_iso = _month_end_iso(yr, month_val)
        if not obs_iso:
            continue
        base_yr = str(rec.get("baseyear") or rec.get("base_year") or "2012").strip()
        rows_by_date[obs_iso] = {
            "series_id": "india_cpi_yoy_pct",
            "market": "IN",
            "obs_date": obs_iso,
            "published_at": obs_iso,
            "value": inf_val,
            "unit": "%",
            "source": f"MOSPI:CPI_{base_yr}",
        }

    return [rows_by_date[d] for d in sorted(rows_by_date)]


def parse_pib_cpi_press_release(
    text: str,
    *,
    obs_month_year: tuple[int, str | int] | None = None,
    published_date: str = "",
) -> dict[str, Any] | None:
    """Fallback parser for official MoSPI/PIB monthly CPI release text."""
    if not text or "consumer price index" not in text.lower():
        return None
    patterns = (
        r"(?:All[-\s]*India\s+)?Year[-\s]*on[-\s]*year\s+inflation\s+rate\s+based\s+on\s+All[-\s]*India\s+CPI\s*\(?Combined\)?\s*(?:for\s+[^0-9]{0,30}\d{4}\s*)?(?:is|stood\s+at|remained\s+at)?\s*(-?\d+(?:\.\d+)?)\s*%",
        r"(?:CPI\s*\(?General\)?|headline\s+(?:CPI|retail)\s+inflation)[^0-9%]{0,40}Combined[^0-9%]{0,40}(-?\d+(?:\.\d+)?)\s*%",
    )
    val: float | None = None
    for pat in patterns:
        m = re.search(pat, text, re.I)
        if m:
            val = round(float(m.group(1)), 4)
            break
    if val is None:
        return None

    obs_iso = ""
    if obs_month_year is not None:
        obs_iso = _month_end_iso(obs_month_year[0], obs_month_year[1])
    if not obs_iso:
        month_match = re.search(
            r"for\s+(?:the\s+month\s+of\s+)?([A-Za-z]+)[,\s]+(20\d{2})",
            text,
            re.I,
        )
        if month_match:
            yr = int(month_match.group(2))
            obs_iso = _month_end_iso(yr, month_match.group(1))
    obs_iso = obs_iso or published_date
    if not obs_iso:
        return None
    return {
        "series_id": "india_cpi_yoy_pct",
        "market": "IN",
        "obs_date": obs_iso,
        "published_at": published_date or obs_iso,
        "value": val,
        "unit": "%",
        "source": "PIB:MOSPI_CPI",
    }


def _fetch_rbi_rates(http: PoliteClient, *, fallback_date: str | None) -> list[dict[str, Any]]:
    try:
        html = http.get_text(RBI_HOME_URL)
        return parse_rbi_homepage_rates(html, fallback_date=fallback_date)
    except Exception as exc:
        log.warning("RBI homepage rate fetch failed: %s", exc)
        return []


def _fetch_mospi_cpi(http: PoliteClient) -> list[dict[str, Any]]:
    # MoSPI 2024=100 base series requires year + state_code=1 (All India) + sector_code=3 (Combined).
    ref_year = datetime.now(UTC).year
    years_param = f"{ref_year - 1},{ref_year}"
    endpoints = (
        f"{MOSPI_BASE_URL}/api/cpi/getCPIData?base_year=2024&series=Current&year={years_param}&state_code=1&sector_code=3&division_code=0&limit=50",
        f"{MOSPI_BASE_URL}/api/cpi/getCPIData?base_year=2024&series=Current&year={years_param}&state_code=1&sector_code=3&limit=200",
        f"{MOSPI_BASE_URL}/api/cpi/getCPIIndex?base_year=2012&series=Current&state_code=99&sector_code=3&limit=200",
    )
    for url in endpoints:
        try:
            payload = json.loads(http.get_text(url))
            parsed = parse_mospi_cpi_payload(payload)
            if parsed:
                return [parsed[-1]]
        except Exception as exc:
            log.warning("MoSPI CPI fetch failed (%s): %s", url, exc)
    return []


def _fetch_fred_india_fallbacks(
    http: PoliteClient,
    *,
    missing: set[str],
) -> list[dict[str, Any]]:
    specs = (
        FredSeriesSpec("in_10y_yield_pct", "INDIRLTLT01STM", "IN", "%", cadence="monthly"),
        FredSeriesSpec("india_cpi_yoy_pct", "CPALTT01INM659N", "IN", "%", cadence="monthly"),
    )
    rows: list[dict[str, Any]] = []
    for spec in specs:
        if spec.series_id not in missing:
            continue
        url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={spec.fred_code}"
        try:
            parsed = parse_fred_csv(http.get_text(url), spec, lookback_limit=30)
            if parsed:
                rows.append(parsed[-1])
        except Exception as exc:
            log.warning("FRED India fallback failed for %s: %s", spec.series_id, exc)
    return rows


def fetch_india_macro_series(
    *,
    client: PoliteClient | None = None,
    as_of_date: str | None = None,
) -> list[dict[str, Any]]:
    """Fetch official RBI sovereign rates & MoSPI CPI inflation with safe fallbacks."""
    http = client or PoliteClient(min_delay=0.8, timeout=25)
    rows: list[dict[str, Any]] = []
    rows.extend(_fetch_rbi_rates(http, fallback_date=as_of_date))
    rows.extend(_fetch_mospi_cpi(http))

    have = {r["series_id"] for r in rows}
    missing = {"in_10y_yield_pct", "india_cpi_yoy_pct"} - have
    if missing:
        rows.extend(_fetch_fred_india_fallbacks(http, missing=missing))
    return rows
