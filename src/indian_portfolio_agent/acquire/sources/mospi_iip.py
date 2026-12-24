"""
Official MoSPI eSankhyiki Monthly IIP (2022-23 base) fetcher & trend aggregator.

Subtask 3 of Quantitative Official India Feeds:
Pulls 43 monthly Index of Industrial Production series (General, 2-digit NIC
Manufacturing verticals, Electricity/Renewable vs Non-Renewable, Water Supply,
and Use-based categories) from ``api.mospi.gov.in`` and computes YoY + 3M/6M
momentum for canonical sectors and granular sub-sectors.
"""
from __future__ import annotations

import calendar
import json
import logging
from collections import defaultdict
from collections.abc import Mapping
from datetime import UTC, date, datetime
from typing import Any

from indian_portfolio_agent.acquire.http import PoliteClient

log = logging.getLogger(__name__)

MOSPI_IIP_URL = "https://api.mospi.gov.in/api/iip/getIipMonthly"

_MONTH_NUM: dict[str, int] = {
    "january": 1, "jan": 1,
    "february": 2, "feb": 2,
    "march": 3, "mar": 3,
    "april": 4, "apr": 4,
    "may": 5,
    "june": 6, "jun": 6,
    "july": 7, "jul": 7,
    "august": 8, "aug": 8,
    "september": 9, "sep": 9,
    "october": 10, "oct": 10,
    "november": 11, "nov": 11,
    "december": 12, "dec": 12,
}

# Exact (sub_category_or_category) -> canonical sectors & sub_sectors.
IIP_SERIES_MAP: dict[str, dict[str, tuple[str, ...]]] = {
    "Manufacture of Chemicals and Chemical Products": {
        "canonical_sectors": ("Manufacturing",),
        "sub_sectors": ("specialty_chemicals",),
    },
    "Manufacture of basic pharmaceutical products and pharmaceutical preparations": {
        "canonical_sectors": ("Pharmaceuticals",),
        "sub_sectors": ("cdmo_api_pharma", "pharma_formulations"),
    },
    "Manufacture of Computer, Electronic and Optical Products": {
        "canonical_sectors": ("Manufacturing",),
        "sub_sectors": ("electronics_ems",),
    },
    "Manufacture of Electrical Equipment": {
        "canonical_sectors": ("Manufacturing", "Energy & Power"),
        "sub_sectors": ("capital_goods_grid_power", "electronics_ems"),
    },
    "Manufacture of Machinery and Equipment n.e.c.": {
        "canonical_sectors": ("Manufacturing", "Defence"),
        "sub_sectors": ("industrial_precision_mfg", "capital_goods_grid_power"),
    },
    "Manufacture of Basic Metals": {
        "canonical_sectors": ("Steel & Metals",),
        "sub_sectors": ("metals_mining",),
    },
    "Manufacture of Fabricated Metal Products, Except Machinery and Equipment": {
        "canonical_sectors": ("Manufacturing", "Steel & Metals"),
        "sub_sectors": ("industrial_precision_mfg",),
    },
    "Manufacture of Motor Vehicles, Trailers and Semi-trailers": {
        "canonical_sectors": ("Automotive",),
        "sub_sectors": ("auto_oems", "auto_components"),
    },
    "Manufacture of Other Transport Equipment": {
        "canonical_sectors": ("Automotive", "Defence", "Logistics & Transport"),
        "sub_sectors": ("defence_aerospace", "auto_components"),
    },
    "Manufacture of Coke and Refined Petroleum Products": {
        "canonical_sectors": ("Oil & Gas",),
        "sub_sectors": ("oil_gas_energy",),
    },
    "Manufacture of Textiles": {
        "canonical_sectors": ("Textiles & Apparel",),
        "sub_sectors": ("apparel_textile_exporters",),
    },
    "Manufacture of Wearing Apparel": {
        "canonical_sectors": ("Textiles & Apparel",),
        "sub_sectors": ("apparel_textile_exporters",),
    },
    "Manufacture of Food Products": {
        "canonical_sectors": ("Food Processing", "Consumer Goods"),
        "sub_sectors": ("consumer_fmcg_durables",),
    },
    "Manufacture of Beverages": {
        "canonical_sectors": ("Consumer Goods", "Food Processing"),
        "sub_sectors": ("consumer_fmcg_durables",),
    },
    "Manufacture of Other Non-metallic Mineral Products": {
        "canonical_sectors": ("Infrastructure",),
        "sub_sectors": ("epc_construction_materials",),
    },
    "Electricity & Gas Supply": {
        "canonical_sectors": ("Energy & Power",),
        "sub_sectors": ("power_generation_renewables", "power_transmission"),
    },
    "Renewable Electricity": {
        "canonical_sectors": ("Energy & Power",),
        "sub_sectors": ("power_generation_renewables",),
    },
    "Non-Renewable Electricity": {
        "canonical_sectors": ("Energy & Power",),
        "sub_sectors": ("power_generation_renewables", "power_transmission"),
    },
    "Water Supply, Sewerage & Waste Management": {
        "canonical_sectors": ("Water & Sanitation",),
        "sub_sectors": ("water_treatment_epc",),
    },
    "Fuel Minerals": {
        "canonical_sectors": ("Coal & Mining", "Oil & Gas"),
        "sub_sectors": ("coal_mining", "oil_gas_energy"),
    },
    "Metallic Minerals incl. Rare Earth Minerals": {
        "canonical_sectors": ("Steel & Metals", "Coal & Mining"),
        "sub_sectors": ("metals_mining",),
    },
    "Capital Goods": {
        "canonical_sectors": ("Manufacturing", "Defence", "Infrastructure"),
        "sub_sectors": ("capital_goods_grid_power", "industrial_precision_mfg", "defence_aerospace"),
    },
    "Infrastructure/ Construction Goods": {
        "canonical_sectors": ("Infrastructure", "Housing & Real Estate"),
        "sub_sectors": ("epc_construction_materials", "real_estate_developers", "water_treatment_epc"),
    },
    "Consumer Durables": {
        "canonical_sectors": ("Consumer Goods", "Automotive"),
        "sub_sectors": ("consumer_fmcg_durables", "electronics_ems"),
    },
    "Consumer Non-durables": {
        "canonical_sectors": ("Consumer Goods", "Pharmaceuticals"),
        "sub_sectors": ("consumer_fmcg_durables", "pharma_formulations"),
    },
    "Manufacturing": {
        "canonical_sectors": ("Manufacturing",),
        "sub_sectors": (),
    },
}


def _to_month_end_iso(year_raw: Any, month_raw: Any) -> str:
    try:
        yr = int(year_raw)
    except (TypeError, ValueError):
        return ""
    if isinstance(month_raw, int) or str(month_raw).strip().isdigit():
        mo = int(str(month_raw).strip())
    else:
        mo = _MONTH_NUM.get(str(month_raw).strip().lower(), 0)
    if not (1 <= mo <= 12):
        return ""
    return date(yr, mo, calendar.monthrange(yr, mo)[1]).isoformat()


def _to_float(val: Any) -> float | None:
    if val in (None, "", "-", "NA"):
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def _classify_iip_regime(latest_yoy: float, avg_3m: float, avg_6m: float) -> str:
    momentum = avg_3m - avg_6m
    if latest_yoy < 0.0:
        return "CONTRACTING"
    if latest_yoy >= 5.0 and momentum >= 0.5:
        return "ACCELERATING"
    if avg_3m >= 3.0 and momentum <= -2.0:
        return "DECELERATING"
    if latest_yoy >= 3.0:
        return "EXPANDING"
    return "SOFT"


def parse_mospi_iip_records(records: list[Mapping[str, Any]]) -> dict[str, Any]:
    """Normalize MoSPI monthly IIP records into sector & sub-sector momentum stats."""
    grouped: dict[str, dict[str, tuple[float | None, float, str, str, str]]] = defaultdict(dict)

    for rec in records:
        if not isinstance(rec, Mapping):
            continue
        obs_iso = _to_month_end_iso(rec.get("year"), rec.get("month") or rec.get("month_code"))
        yoy = _to_float(rec.get("growth_rate"))
        idx_val = _to_float(rec.get("index"))
        if not obs_iso or yoy is None:
            continue

        rtype = str(rec.get("type") or "").strip()
        cat = str(rec.get("category") or "").strip()
        sub = str(rec.get("sub_category") or "").strip()
        key = sub if sub else cat
        if not key:
            continue
        grouped[key][obs_iso] = (idx_val, yoy, rtype, cat, sub)

    if not grouped:
        return {}

    iip_sectors: dict[str, dict[str, Any]] = {}
    headline_yoy: float | None = None
    mfg_yoy: float | None = None
    latest_overall_date = ""

    for key in sorted(grouped):
        series = grouped[key]
        ordered_dates = sorted(series)
        latest_date = ordered_dates[-1]
        if latest_date > latest_overall_date:
            latest_overall_date = latest_date

        yoy_vals = [series[d][1] for d in ordered_dates]
        latest_idx, latest_yoy, rtype, cat, sub = series[latest_date]
        avg_3m = round(sum(yoy_vals[-3:]) / min(3, len(yoy_vals)), 2)
        avg_6m = round(sum(yoy_vals[-6:]) / min(6, len(yoy_vals)), 2)
        momentum = round(avg_3m - avg_6m, 2)

        if key == "General" and rtype.lower() == "general":
            headline_yoy = round(latest_yoy, 2)
            continue
        if key == "Manufacturing" and sub == "":
            mfg_yoy = round(latest_yoy, 2)

        if key not in IIP_SERIES_MAP:
            continue
        mapping = IIP_SERIES_MAP[key]
        iip_sectors[key] = {
            "type": rtype,
            "category": cat,
            "canonical_sectors": list(mapping["canonical_sectors"]),
            "sub_sectors": list(mapping["sub_sectors"]),
            "as_of": latest_date,
            "latest_index": round(latest_idx, 2) if latest_idx is not None else None,
            "latest_yoy_pct": round(latest_yoy, 2),
            "avg_3m_yoy_pct": avg_3m,
            "avg_6m_yoy_pct": avg_6m,
            "momentum_delta_pp": momentum,
            "months_observed": len(yoy_vals),
            "regime": _classify_iip_regime(latest_yoy, avg_3m, avg_6m),
        }

    return {
        "iip_as_of": latest_overall_date,
        "iip_general_yoy_pct": headline_yoy,
        "iip_mfg_yoy_pct": mfg_yoy,
        "iip_sectors": iip_sectors,
    }


def _fetch_year_pages(http: PoliteClient, year: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    page = 1
    total_pages = 1
    while page <= total_pages:
        url = f"{MOSPI_IIP_URL}?base_year=2022-23&year={year}&limit=200&page={page}"
        payload = json.loads(http.get_text(url))
        batch = payload.get("data")
        if isinstance(batch, list):
            rows.extend(batch)
        meta = payload.get("meta_data") or {}
        try:
            total_pages = max(1, int(meta.get("totalPages") or 1))
        except (TypeError, ValueError):
            total_pages = 1
        page += 1
    return rows


def fetch_mospi_iip_sectors(
    *,
    client: PoliteClient | None = None,
    ref_year: int | None = None,
) -> dict[str, Any]:
    """Fetch 2022-23 base MoSPI monthly IIP across current & prior year for 6M momentum."""
    http = client or PoliteClient(min_delay=0.5, timeout=25)
    yr = ref_year or datetime.now(UTC).year
    all_records: list[dict[str, Any]] = []
    for y in (yr - 1, yr):
        try:
            all_records.extend(_fetch_year_pages(http, y))
        except Exception as exc:
            log.warning("MoSPI IIP fetch failed for year %s: %s", y, exc)
    return parse_mospi_iip_records(all_records)
