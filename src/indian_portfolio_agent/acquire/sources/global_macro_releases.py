"""
Official & open press-release fetchers for non-FRED global macro indicators:
- ``china_ppi_yoy_pct`` from State Council PRC English statistics (english.www.gov.cn)
- ``india_mfg_pmi`` from Prasar Bharati / AIR News WP REST JSON (newsonair.gov.in)
- ``us_ism_mfg_pmi`` from PRNewswire official ISM press archive (prnewswire.com)
- ``fed_funds_rate_pct`` daily EFFR from Federal Reserve Bank of New York JSON API
"""
from __future__ import annotations

import calendar
import json
import logging
import re
from datetime import UTC, date, datetime
from typing import Any
from urllib.parse import urljoin

from bs4 import BeautifulSoup

from indian_portfolio_agent.acquire.http import PoliteClient

log = logging.getLogger(__name__)

CHINA_GOV_STATS_URL = "https://english.www.gov.cn/archive/statistics/"
NEWSONAIR_PMI_JSON_URL = "https://newsonair.gov.in/wp-json/wp/v2/posts?search=Manufacturing+PMI&per_page=8"
PRNEWSWIRE_ISM_URL = "https://www.prnewswire.com/news/institute-for-supply-management/"
NYFED_EFFR_URL = "https://markets.newyorkfed.org/api/rates/unsecured/effr/last/5.json"

_MONTH_NUM: dict[str, int] = {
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

_CHINA_PPI_HEADLINE_RE = re.compile(
    r"China['’]?s\s+PPI\s+"
    r"(rises|rose|up|gains|gained|increases|increased|falls|fell|down|drops|dropped|declines|declined|slips|slipped|dips|dipped|flat|unchanged)\s+"
    r"(?:by\s+)?(\d+(?:\.\d+)?)\s*(?:pct|%)"
    r".*?\bin\s+(January|February|March|April|May|June|July|August|September|October|November|December)\b",
    re.I,
)
_CHINA_PPI_FLAT_RE = re.compile(
    r"China['’]?s\s+PPI\s+(?:remains?\s+|stays?\s+)?(flat|unchanged)\b.*?\bin\s+"
    r"(January|February|March|April|May|June|July|August|September|October|November|December)\b",
    re.I,
)
_URL_YM_RE = re.compile(r"/(\d{4})(\d{2})/(\d{2})/")

_INDIA_PMI_RE = re.compile(
    r"Manufacturing\s+(?:Purchasing\s+Managers[’']?\s+Index\s*\(PMI\)|PMI)\s*"
    r"(?:rose|fell|slipped|edged|remained|stood|jumped|eased|accelerated|inched|at|to|was)?\s*"
    r"(?:at|to)?\s*(\d{2}(?:\.\d+)?)\s+in\s+"
    r"(January|February|March|April|May|June|July|August|September|October|November|December)\b",
    re.I,
)

_US_ISM_RE = re.compile(
    r"Manufacturing\s+PMI[^\d;]{0,16}?(?:at|registered)?\s*(\d{2}(?:\.\d+)?)\s*%?\s*"
    r"[;,\-–—]\s*(January|February|March|April|May|June|July|August|September|October|November|December)\s+(\d{4})\s+ISM",
    re.I,
)
_PUB_MONTH_DAY_YEAR_RE = re.compile(
    r"\b(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*\s+(\d{1,2}),\s+(\d{4})\b",
    re.I,
)


def _month_end_iso(year: int, month: int) -> str:
    last_day = calendar.monthrange(year, month)[1]
    return date(year, month, last_day).isoformat()


def _infer_obs_year(ref_year: int, ref_month: int, headline_month: int) -> int:
    # e.g., January 2027 release reporting December -> 2026
    return ref_year - 1 if headline_month > ref_month else ref_year


def parse_china_gov_ppi_index(
    html: str,
    *,
    fallback_date: str | None = None,
) -> dict[str, Any] | None:
    """Extract latest monthly China PPI YoY % from ``english.www.gov.cn/archive/statistics/``."""
    if not html or not html.strip():
        return None
    soup = BeautifulSoup(html, "html.parser")
    ref_dt = date.fromisoformat(fallback_date) if fallback_date else datetime.now(UTC).date()
    candidates: list[dict[str, Any]] = []

    for a in soup.find_all("a", href=True):
        txt = re.sub(r"\s+", " ", a.get_text(" ", strip=True))
        href = str(a["href"]).strip()
        if "ppi" not in txt.lower():
            continue

        val: float | None = None
        month_name = ""
        m = _CHINA_PPI_HEADLINE_RE.search(txt)
        if m:
            verb = m.group(1).lower()
            mag = float(m.group(2))
            month_name = m.group(3)
            if verb in {"falls", "fell", "down", "drops", "dropped", "declines", "declined", "slips", "slipped", "dips", "dipped"}:
                val = -abs(mag)
            elif verb in {"flat", "unchanged"}:
                val = 0.0
            else:
                val = abs(mag)
        else:
            mf = _CHINA_PPI_FLAT_RE.search(txt)
            if mf:
                val = 0.0
                month_name = mf.group(2)

        if val is None or not month_name:
            continue
        m_num = _MONTH_NUM.get(month_name.lower(), 0)
        if not m_num:
            continue

        ym = _URL_YM_RE.search(href)
        if ym:
            pub_y, pub_m, pub_d = int(ym.group(1)), int(ym.group(2)), int(ym.group(3))
            pub_iso = date(pub_y, pub_m, pub_d).isoformat()
        else:
            pub_y, pub_m = ref_dt.year, ref_dt.month
            pub_iso = ref_dt.isoformat()

        obs_year = _infer_obs_year(pub_y, pub_m, m_num)
        obs_date = _month_end_iso(obs_year, m_num)
        full_url = urljoin("https:", href) if href.startswith("//") else urljoin(CHINA_GOV_STATS_URL, href)
        candidates.append({
            "series_id": "china_ppi_yoy_pct",
            "market": "CN",
            "obs_date": obs_date,
            "published_at": pub_iso,
            "value": round(val, 2),
            "unit": "% YoY",
            "source": "PRC_GOV:NBS_PPI",
            "headline": txt,
            "url": full_url,
        })

    if not candidates:
        return None
    candidates.sort(key=lambda r: (r["obs_date"], r["published_at"]), reverse=True)
    return candidates[0]


def parse_newsonair_india_pmi_json(payload: str | list[dict[str, Any]]) -> dict[str, Any] | None:
    """Extract latest HSBC India Manufacturing PMI from NewsOnAIR WP REST JSON."""
    items = json.loads(payload) if isinstance(payload, str) else payload
    if not isinstance(items, list):
        return None

    candidates: list[dict[str, Any]] = []
    for post in items:
        if not isinstance(post, dict):
            continue
        pub_raw = str(post.get("date") or "")[:10]
        try:
            pub_dt = date.fromisoformat(pub_raw)
        except ValueError:
            continue

        title_raw = str((post.get("title") or {}).get("rendered") or "")
        body_raw = str((post.get("content") or {}).get("rendered") or "")
        combined = BeautifulSoup(f"{title_raw} {body_raw}", "html.parser").get_text(" ", strip=True)
        combined = re.sub(r"\s+", " ", combined)
        if "manufacturing" not in combined.lower():
            continue

        m = _INDIA_PMI_RE.search(combined)
        if not m:
            continue
        pmi_val = round(float(m.group(1)), 1)
        m_num = _MONTH_NUM.get(m.group(2).lower(), 0)
        if not (25.0 <= pmi_val <= 75.0) or not m_num:
            continue

        obs_year = _infer_obs_year(pub_dt.year, pub_dt.month, m_num)
        obs_date = _month_end_iso(obs_year, m_num)
        candidates.append({
            "series_id": "india_mfg_pmi",
            "market": "IN",
            "obs_date": obs_date,
            "published_at": pub_dt.isoformat(),
            "value": pmi_val,
            "unit": "index",
            "source": "NEWSONAIR:HSBC_PMI",
        })

    if not candidates:
        return None
    candidates.sort(key=lambda r: (r["obs_date"], r["published_at"]), reverse=True)
    return candidates[0]


def parse_prnewswire_ism_pmi(html: str) -> dict[str, Any] | None:
    """Extract latest US ISM Manufacturing PMI from PRNewswire ISM newsroom HTML."""
    if not html or not html.strip():
        return None
    soup = BeautifulSoup(html, "html.parser")
    candidates: list[dict[str, Any]] = []

    for a in soup.find_all("a", href=True):
        txt = re.sub(r"\s+", " ", a.get_text(" ", strip=True))
        m = _US_ISM_RE.search(txt)
        if not m:
            continue
        val = round(float(m.group(1)), 1)
        m_num = _MONTH_NUM.get(m.group(2).lower(), 0)
        yr = int(m.group(3))
        if not (25.0 <= val <= 75.0) or not m_num:
            continue

        obs_date = _month_end_iso(yr, m_num)
        pub_iso = obs_date
        pm = _PUB_MONTH_DAY_YEAR_RE.search(txt)
        if pm:
            pm_num = _MONTH_NUM.get(pm.group(1).lower(), 0)
            if pm_num:
                pub_iso = date(int(pm.group(3)), pm_num, int(pm.group(2))).isoformat()

        candidates.append({
            "series_id": "us_ism_mfg_pmi",
            "market": "US",
            "obs_date": obs_date,
            "published_at": pub_iso,
            "value": val,
            "unit": "index",
            "source": "PRNEWSWIRE:ISM_MFG_PMI",
        })

    if not candidates:
        return None
    candidates.sort(key=lambda r: (r["obs_date"], r["published_at"]), reverse=True)
    return candidates[0]


def parse_nyfed_effr_json(payload: str | dict[str, Any]) -> dict[str, Any] | None:
    """Extract latest daily Effective Federal Funds Rate from NY Fed JSON API."""
    data = json.loads(payload) if isinstance(payload, str) else payload
    if not isinstance(data, dict):
        return None
    rates = data.get("refRates")
    if not isinstance(rates, list):
        return None

    valid: list[dict[str, Any]] = []
    for item in rates:
        if not isinstance(item, dict):
            continue
        if str(item.get("type") or "").upper() != "EFFR":
            continue
        eff_dt = str(item.get("effectiveDate") or "")[:10]
        pct = item.get("percentRate")
        if not eff_dt or pct is None:
            continue
        try:
            date.fromisoformat(eff_dt)
            val = round(float(pct), 4)
        except (ValueError, TypeError):
            continue
        valid.append({
            "series_id": "fed_funds_rate_pct",
            "market": "US",
            "obs_date": eff_dt,
            "published_at": eff_dt,
            "value": val,
            "unit": "%",
            "source": "NYFED:EFFR",
        })

    if not valid:
        return None
    valid.sort(key=lambda r: r["obs_date"], reverse=True)
    return valid[0]


def fetch_global_macro_releases(
    *,
    client: PoliteClient | None = None,
    as_of_date: str | None = None,
) -> list[dict[str, Any]]:
    """Fetch China PPI, India PMI, US ISM Mfg PMI, and NY Fed daily EFFR politely."""
    http = client or PoliteClient()
    rows: list[dict[str, Any]] = []

    fetchers = (
        ("china_ppi", CHINA_GOV_STATS_URL, lambda raw: parse_china_gov_ppi_index(raw, fallback_date=as_of_date)),
        ("india_pmi", NEWSONAIR_PMI_JSON_URL, parse_newsonair_india_pmi_json),
        ("us_ism_pmi", PRNEWSWIRE_ISM_URL, parse_prnewswire_ism_pmi),
        ("nyfed_effr", NYFED_EFFR_URL, parse_nyfed_effr_json),
    )

    for label, url, parser in fetchers:
        try:
            raw = http.get_text(url)
            parsed = parser(raw)
            if parsed:
                # Keep only clean DB columns in macro_rows
                rows.append({
                    "series_id": parsed["series_id"],
                    "market": parsed["market"],
                    "obs_date": parsed["obs_date"],
                    "published_at": parsed["published_at"],
                    "value": parsed["value"],
                    "unit": parsed["unit"],
                    "source": parsed["source"],
                })
        except Exception as exc:
            log.warning("Global macro release fetch failed (%s): %s", label, exc)

    return rows
