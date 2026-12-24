"""
Official CGA (Controller General of Accounts, cga.nic.in) Union Capex acquirer.

Fetches the latest monthly ``Accounts At a Glance`` iframe HTML table for both
the current FY and prior FY same cumulative period (April..Month M) to compute
deterministic ``union_capex_ytd_yoy_pct``, ``% of Budget Estimates``, and
ministry-level execution pace from ``TotalExpenditure*.HTM``.
"""
from __future__ import annotations

import calendar
import logging
import re
from collections.abc import Mapping
from datetime import UTC, date, datetime
from typing import Any
from urllib.parse import urljoin

from bs4 import BeautifulSoup

from indian_portfolio_agent.acquire.http import PoliteClient

log = logging.getLogger(__name__)

CGA_BASE_URL = "https://cga.nic.in"
CGA_MONTHLY_REPORT_TMPL = "https://cga.nic.in/MonthlyReport/Published/{month}/{fy}.aspx"

_IFRAME_SRC_RE = re.compile(r"MonthAccount/\d+/DATA\d+\.htm", re.I)

# Normalized substring key -> canonical & granular sub-sector tags
_MINISTRY_SECTOR_RULES: tuple[tuple[str, str, tuple[str, ...], tuple[str, ...]], ...] = (
    (
        "capital outlay on defence",
        "Defence Capital Outlay",
        ("Defence",),
        ("defence_aerospace",),
    ),
    (
        "ministry of railways",
        "Ministry of Railways",
        ("Infrastructure", "Manufacturing"),
        ("epc_construction_materials", "capital_goods_grid_power"),
    ),
    (
        "ministry of road transport and highways",
        "Ministry of Road Transport & Highways",
        ("Infrastructure",),
        ("epc_construction_materials",),
    ),
    (
        "ministry of new and renewable energy",
        "Ministry of New & Renewable Energy",
        ("Energy & Power", "Infrastructure"),
        ("power_utilities_renewables", "capital_goods_grid_power"),
    ),
    (
        "ministry of power",
        "Ministry of Power",
        ("Energy & Power", "Infrastructure"),
        ("power_utilities_renewables", "capital_goods_grid_power"),
    ),
    (
        "ministry of housing and urban affairs",
        "Ministry of Housing & Urban Affairs",
        ("Infrastructure", "Housing & Real Estate"),
        ("epc_construction_materials", "water_treatment_epc"),
    ),
    (
        "ministry of electronics and information technology",
        "Ministry of Electronics & IT",
        ("Manufacturing", "Digital & IT Services"),
        ("electronics_ems",),
    ),
    (
        "ministry of heavy industries",
        "Ministry of Heavy Industries",
        ("Manufacturing", "Automotive"),
        ("capital_goods_grid_power", "auto_components", "industrial_precision_mfg"),
    ),
    (
        "ministry of commerce and industry",
        "Ministry of Commerce & Industry (DPIIT)",
        ("Manufacturing",),
        ("industrial_precision_mfg", "electronics_ems"),
    ),
    (
        "department of atomic energy",
        "Department of Atomic Energy",
        ("Energy & Power",),
        ("power_utilities_renewables",),
    ),
    (
        "ministry of chemicals and fertilisers",
        "Ministry of Chemicals & Fertilisers",
        ("Manufacturing",),
        ("specialty_chemicals",),
    ),
)


def _fiscal_year_str(cal_year: int, cal_month: int) -> str:
    fy_start = cal_year if cal_month >= 4 else cal_year - 1
    return f"{fy_start}-{fy_start + 1}"


def _prior_fiscal_year_str(fy: str) -> str:
    start, end = fy.split("-", 1)
    return f"{int(start) - 1}-{int(end) - 1}"


def _month_end_iso(cal_year: int, cal_month: int) -> str:
    last_day = calendar.monthrange(cal_year, cal_month)[1]
    return date(cal_year, cal_month, last_day).isoformat()


def _recent_fiscal_months(ref: date, count: int = 6) -> list[tuple[int, int, str]]:
    """Return [(cal_year, cal_month, 'YYYY-(YYYY+1)'), ...] walking backwards."""
    out: list[tuple[int, int, str]] = []
    y, m = ref.year, ref.month
    for _ in range(count):
        out.append((y, m, _fiscal_year_str(y, m)))
        m -= 1
        if m == 0:
            m = 12
            y -= 1
    return out


def _clean_float(raw: str) -> float | None:
    s = re.sub(r"[(),%\s]", "", raw or "")
    if not s or s in {"-", "--", "NA"}:
        return None
    try:
        return float(s)
    except ValueError:
        return None


def extract_cga_iframe_src(html: str, base_url: str = CGA_BASE_URL) -> str | None:
    """Locate the ``DATA*.htm`` monthly report iframe URL inside CGA wrapper HTML."""
    if not html or not html.strip():
        return None
    soup = BeautifulSoup(html, "html.parser")
    for fr in soup.find_all("iframe"):
        src = str(fr.get("src") or "").strip()
        if src and _IFRAME_SRC_RE.search(src):
            # Strip random cache-buster query param for stable canonical URL
            clean_src = src.split("?", 1)[0]
            return urljoin(base_url, clean_src)
    return None


def parse_cga_data_summary(html: str, *, base_data_url: str = "") -> dict[str, Any]:
    """Parse key rows (Capital Expenditure, Total Expenditure, Fiscal Deficit) from ``DATA*.htm``."""
    if not html or not html.strip():
        return {}
    soup = BeautifulSoup(html, "html.parser")

    total_exp_href = ""
    for a in soup.find_all("a", href=True):
        href = str(a["href"]).strip()
        if "totalexpenditure" in href.lower():
            total_exp_href = urljoin(base_data_url, href) if base_data_url else href
            break

    metrics: dict[str, dict[str, float | None]] = {}
    targets = {
        "capital expenditure": "capital_expenditure",
        "total expenditure": "total_expenditure",
        "revenue receipts": "revenue_receipts",
        "fiscal deficit": "fiscal_deficit",
    }

    for tr in soup.find_all("tr"):
        cells = [re.sub(r"\s+", " ", td.get_text(" ", strip=True)) for td in tr.find_all(["th", "td"])]
        if len(cells) < 4:
            continue
        joined_head = " ".join(cells[:2]).lower()
        matched_key = None
        for needle, canonical in targets.items():
            if needle in joined_head:
                matched_key = canonical
                break
        if not matched_key or matched_key in metrics:
            continue

        # Extract the numeric sequence after description: [BE, Actuals, cur%, coppy%]
        nums: list[float] = []
        for c in cells[1:]:
            if re.fullmatch(r"[(]?\s*-?\d[\d,]*(?:\.\d+)?\s*%?\s*[)]?", c):
                val = _clean_float(c)
                if val is not None:
                    nums.append(val)
        if len(nums) >= 2:
            metrics[matched_key] = {
                "be_inr_cr": round(nums[0], 2),
                "actuals_inr_cr": round(nums[1], 2),
                "pct_of_be": round(nums[2], 2) if len(nums) >= 3 else None,
                "coppy_pct_of_be": round(nums[3], 2) if len(nums) >= 4 else None,
            }

    if total_exp_href:
        metrics["_total_expenditure_url"] = {"href": total_exp_href}  # type: ignore[dict-item]
    return metrics


def _normalize_ministry_label(raw: str) -> str:
    # Split smashed CamelCase artifacts from Word->HTML export (e.g. "onDefenceServices")
    spaced = re.sub(r"([a-z])([A-Z])", r"\1 \2", raw or "")
    return re.sub(r"\s+", " ", spaced).strip().lower()


def parse_cga_ministry_expenditure(html: str) -> dict[str, dict[str, Any]]:
    """Parse ministry/capital-outlay execution pace vs BE and COPPY from ``TotalExpenditure*.HTM``."""
    if not html or not html.strip():
        return {}
    soup = BeautifulSoup(html, "html.parser")
    out: dict[str, dict[str, Any]] = {}

    for tr in soup.find_all("tr"):
        cells = [re.sub(r"\s+", " ", td.get_text(" ", strip=True)) for td in tr.find_all(["th", "td"])]
        if len(cells) < 6:
            continue
        label_norm = _normalize_ministry_label(cells[1])
        if not label_norm:
            continue
        for needle, display_name, canon_secs, sub_secs in _MINISTRY_SECTOR_RULES:
            if needle in label_norm and display_name not in out:
                be = _clean_float(cells[2])
                actuals = _clean_float(cells[3])
                pct_be = _clean_float(cells[4])
                coppy_pct = _clean_float(cells[5])
                if be is None or actuals is None:
                    continue
                pace_delta = round(pct_be - coppy_pct, 1) if (pct_be is not None and coppy_pct is not None) else None
                out[display_name] = {
                    "be_inr_cr": round(be, 2),
                    "actuals_inr_cr": round(actuals, 2),
                    "pct_of_be": round(pct_be, 1) if pct_be is not None else None,
                    "coppy_pct_of_be": round(coppy_pct, 1) if coppy_pct is not None else None,
                    "pace_delta_pp": pace_delta,
                    "canonical_sectors": list(canon_secs),
                    "sub_sectors": list(sub_secs),
                }
                break
    return out


def fetch_cga_union_capex(
    *,
    client: PoliteClient | None = None,
    as_of_date: str | None = None,
) -> dict[str, Any]:
    """Fetch latest CGA Union Accounts + prior-FY comparative month + ministry capex pace."""
    http = client or PoliteClient()
    ref_dt = date.fromisoformat(as_of_date) if as_of_date else datetime.now(UTC).date()

    chosen: tuple[int, int, str, str] | None = None
    for cal_year, cal_month, fy in _recent_fiscal_months(ref_dt, count=6):
        wrapper_url = CGA_MONTHLY_REPORT_TMPL.format(month=cal_month, fy=fy)
        try:
            wrapper_html = http.get_text(wrapper_url)
        except Exception as exc:
            log.debug("CGA wrapper fetch skipped (%s): %s", wrapper_url, exc)
            continue
        iframe_url = extract_cga_iframe_src(wrapper_html, CGA_BASE_URL)
        if iframe_url:
            chosen = (cal_year, cal_month, fy, iframe_url)
            break

    if chosen is None:
        return {}

    cal_year, cal_month, fy, cur_data_url = chosen
    obs_date = _month_end_iso(cal_year, cal_month)

    try:
        cur_html = http.get_text(cur_data_url)
    except Exception as exc:
        log.warning("CGA current DATA HTML failed (%s): %s", cur_data_url, exc)
        return {}

    cur_summary = parse_cga_data_summary(cur_html, base_data_url=cur_data_url)
    cur_capex = cur_summary.get("capital_expenditure")
    if not cur_capex or not cur_capex.get("actuals_inr_cr"):
        return {}

    # Prior year identical YTD period for exact YoY growth
    prev_fy = _prior_fiscal_year_str(fy)
    prev_wrapper_url = CGA_MONTHLY_REPORT_TMPL.format(month=cal_month, fy=prev_fy)
    prev_capex_actuals: float | None = None
    try:
        prev_wrapper_html = http.get_text(prev_wrapper_url)
        prev_data_url = extract_cga_iframe_src(prev_wrapper_html, CGA_BASE_URL)
        if prev_data_url:
            prev_summary = parse_cga_data_summary(http.get_text(prev_data_url), base_data_url=prev_data_url)
            prev_capex = prev_summary.get("capital_expenditure") or {}
            prev_capex_actuals = prev_capex.get("actuals_inr_cr")  # type: ignore[assignment]
    except Exception as exc:
        log.warning("CGA prior-FY fetch failed (%s): %s", prev_wrapper_url, exc)

    capex_yoy: float | None = None
    if prev_capex_actuals and prev_capex_actuals > 0:
        capex_yoy = round(((float(cur_capex["actuals_inr_cr"]) / float(prev_capex_actuals)) - 1.0) * 100.0, 2)

    ministry_sectors: dict[str, dict[str, Any]] = {}
    tot_exp_link = cur_summary.pop("_total_expenditure_url", None)
    if isinstance(tot_exp_link, Mapping) and tot_exp_link.get("href"):
        try:
            tot_html = http.get_text(str(tot_exp_link["href"]))
            ministry_sectors = parse_cga_ministry_expenditure(tot_html)
        except Exception as exc:
            log.warning("CGA TotalExpenditure fetch failed (%s): %s", tot_exp_link["href"], exc)

    macro_rows: list[dict[str, Any]] = []
    if capex_yoy is not None:
        macro_rows.append({
            "series_id": "union_capex_ytd_yoy_pct",
            "market": "IN",
            "obs_date": obs_date,
            "published_at": obs_date,
            "value": capex_yoy,
            "unit": "% YoY YTD",
            "source": f"CGA:ACCOUNTS_GLANCE({fy})",
        })

    return {
        "cga_as_of": obs_date,
        "cga_fy": fy,
        "cga_source_url": cur_data_url,
        "union_capex_ytd_yoy_pct": capex_yoy,
        "union_capex_be_inr_cr": cur_capex.get("be_inr_cr"),
        "union_capex_actuals_inr_cr": cur_capex.get("actuals_inr_cr"),
        "union_capex_prior_ytd_inr_cr": prev_capex_actuals,
        "union_capex_pct_of_be": cur_capex.get("pct_of_be"),
        "union_capex_coppy_pct_of_be": cur_capex.get("coppy_pct_of_be"),
        "cga_capex_sectors": ministry_sectors,
        "macro_rows": macro_rows,
    }
