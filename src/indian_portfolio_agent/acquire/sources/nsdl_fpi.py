"""
Official NSDL Fortnightly Sector-wise FPI Investment scraper & aggregator.

Subtask 2 of Quantitative Official India Feeds:
Parses ``FPI_Fortnightly_Selection.aspx`` dropdown URLs and the static HTML
tables under ``StaticReports/Fortnightly_Sector_wise_FII_Investment_Data/``.
Each static report contains two consecutive fortnightly net-flow blocks plus
opening/closing AUC in INR Crore, allowing trailing 90-day (6-fortnight) totals
across ~24 sectors and headline ``net_fpi_equity_90d_inr_cr``.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from datetime import datetime
from typing import Any
from urllib.parse import urljoin

from bs4 import BeautifulSoup

from indian_portfolio_agent.acquire.http import PoliteClient

log = logging.getLogger(__name__)

NSDL_SELECTION_URL = "https://www.fpi.nsdl.co.in/web/Reports/FPI_Fortnightly_Selection.aspx"
NSDL_WEB_BASE = "https://www.fpi.nsdl.co.in/web/"

# Mapping from official NSDL sector labels -> canonical portfolio sectors & sub-sectors.
NSDL_SECTOR_MAP: dict[str, dict[str, tuple[str, ...]]] = {
    "Automobile and Auto Components": {
        "canonical_sectors": ("Automotive",),
        "sub_sectors": ("auto_oems", "auto_components"),
    },
    "Capital Goods": {
        "canonical_sectors": ("Manufacturing", "Defence", "Infrastructure"),
        "sub_sectors": ("capital_goods_grid_power", "industrial_precision_mfg", "defence_aerospace", "electronics_ems"),
    },
    "Chemicals": {
        "canonical_sectors": ("Manufacturing",),
        "sub_sectors": ("specialty_chemicals",),
    },
    "Construction": {
        "canonical_sectors": ("Infrastructure",),
        "sub_sectors": ("epc_construction_materials", "water_treatment_epc"),
    },
    "Construction Materials": {
        "canonical_sectors": ("Infrastructure",),
        "sub_sectors": ("epc_construction_materials",),
    },
    "Consumer Durables": {
        "canonical_sectors": ("Consumer Goods",),
        "sub_sectors": ("consumer_fmcg_durables",),
    },
    "Consumer Services": {
        "canonical_sectors": ("Consumer Goods", "Services (General)"),
        "sub_sectors": ("consumer_internet_platforms", "consumer_retail_services"),
    },
    "Fast Moving Consumer Goods": {
        "canonical_sectors": ("Consumer Goods",),
        "sub_sectors": ("consumer_fmcg_durables",),
    },
    "Financial Services": {
        "canonical_sectors": ("Banking & Finance", "Capital Markets", "Insurance"),
        "sub_sectors": ("banks", "nbfc_credit", "exchanges_wealth_amc", "insurance", "housing_finance"),
    },
    "Healthcare": {
        "canonical_sectors": ("Pharmaceuticals", "Healthcare"),
        "sub_sectors": ("cdmo_api_pharma", "pharma_formulations", "hospitals_diagnostics"),
    },
    "Information Technology": {
        "canonical_sectors": ("Digital & IT Services",),
        "sub_sectors": ("it_services_erd",),
    },
    "Media, Entertainment & Publication": {
        "canonical_sectors": ("Media & Entertainment",),
        "sub_sectors": ("consumer_retail_services",),
    },
    "Metals & Mining": {
        "canonical_sectors": ("Steel & Metals", "Coal & Mining"),
        "sub_sectors": ("metals_mining", "coal_mining"),
    },
    "Oil, Gas & Consumable Fuels": {
        "canonical_sectors": ("Oil & Gas",),
        "sub_sectors": ("oil_gas_energy",),
    },
    "Power": {
        "canonical_sectors": ("Energy & Power",),
        "sub_sectors": ("power_generation_renewables", "power_transmission"),
    },
    "Realty": {
        "canonical_sectors": ("Housing & Real Estate",),
        "sub_sectors": ("real_estate_developers",),
    },
    "Services": {
        "canonical_sectors": ("Services (General)", "Logistics & Transport", "Aviation"),
        "sub_sectors": ("logistics_ports", "aviation_airports"),
    },
    "Telecommunication": {
        "canonical_sectors": ("Telecom",),
        "sub_sectors": ("telecom_infra",),
    },
    "Textiles": {
        "canonical_sectors": ("Textiles & Apparel",),
        "sub_sectors": ("apparel_textile_exporters",),
    },
    "Utilities": {
        "canonical_sectors": ("Energy & Power", "Water & Sanitation"),
        "sub_sectors": ("water_treatment_epc", "power_transmission"),
    },
}


@dataclass(frozen=True)
class NsdlFortnightSlice:
    label: str
    end_date: str                 # YYYY-MM-DD
    grand_total_inr_cr: float
    sector_flows_inr_cr: dict[str, float]


@dataclass(frozen=True)
class NsdlSectorReport:
    report_date: str              # YYYY-MM-DD of closing AUC
    slices: tuple[NsdlFortnightSlice, ...]
    closing_auc_inr_cr: dict[str, float]
    grand_total_closing_auc_inr_cr: float


def _parse_num(raw: str) -> float | None:
    cleaned = raw.replace(",", "").strip()
    if not cleaned or cleaned in ("-", "--", "NA"):
        return None
    neg = False
    if cleaned.startswith("(") and cleaned.endswith(")"):
        neg = True
        cleaned = cleaned[1:-1].strip()
    try:
        val = float(cleaned)
    except ValueError:
        return None
    return -val if neg else val


def _parse_period_end_date(label: str) -> str:
    # Matches "Dec 15, 2026", "December 01-15, 2026", "November 16-30, 2026"
    m_range = re.search(r"([A-Za-z]+)\s+\d{1,2}\s*-\s*(\d{1,2}),\s*(20\d{2})", label)
    if m_range:
        candidate = f"{m_range.group(1)} {m_range.group(2)}, {m_range.group(3)}"
        for fmt in ("%B %d, %Y", "%b %d, %Y"):
            try:
                return datetime.strptime(candidate, fmt).date().isoformat()
            except ValueError:
                pass
    m_single = re.search(r"([A-Za-z]+\s+\d{1,2},\s*20\d{2})", label)
    if m_single:
        txt = re.sub(r"\s+", " ", m_single.group(1)).strip()
        for fmt in ("%B %d, %Y", "%b %d, %Y"):
            try:
                return datetime.strptime(txt, fmt).date().isoformat()
            except ValueError:
                pass
    return ""


def parse_nsdl_fortnightly_selection(html: str) -> list[tuple[str, str]]:
    """Return sorted ``(obs_date, absolute_url)`` pairs newest-first from ``ddlfortnighly``."""
    soup = BeautifulSoup(html, "html.parser")
    sel = soup.find("select", attrs={"name": re.compile(r"ddlfortnighly", re.I)})
    if sel is None:
        return []
    out: list[tuple[str, str]] = []
    for opt in sel.find_all("option"):
        val = (opt.get("value") or "").strip()
        label = opt.get_text(" ", strip=True)
        if not val or "StaticReports" not in val:
            continue
        rel = val[2:] if val.startswith("~/") else val.lstrip("/")
        url = urljoin(NSDL_WEB_BASE, rel)
        obs = _parse_period_end_date(label)
        if obs:
            out.append((obs, url))
    out.sort(key=lambda item: item[0], reverse=True)
    return out


def _expand_row_texts(tr) -> list[str]:
    expanded: list[str] = []
    for cell in tr.find_all(["th", "td"]):
        cs = int(cell.get("colspan") or 1)
        txt = cell.get_text(" ", strip=True)
        expanded.extend([txt] * max(1, cs))
    return expanded


def _locate_inr_equity_columns(rows: list[Any]) -> tuple[list[tuple[str, int]], int | None, str]:
    """Identify ``(net_label, inr_equity_col_idx)`` slices and closing AUC column dynamically."""
    if len(rows) < 4:
        return [], None, ""
    h0 = _expand_row_texts(rows[0])
    h1 = _expand_row_texts(rows[1])
    h3 = _expand_row_texts(rows[3])
    width = min(len(h0), len(h1), len(h3))

    # Group contiguous runs in h0 by label
    slices: list[tuple[str, int]] = []
    closing_auc_col: int | None = None
    report_date = ""

    idx = 0
    while idx < width:
        grp = h0[idx]
        if not grp:
            idx += 1
            continue
        end = idx
        while end < width and h0[end] == grp:
            end += 1

        # Within [idx, end), find the first column matching IN INR Cr. and Equity in h3
        eq_col: int | None = None
        for col in range(idx, end):
            if "inr" in h1[col].lower() and h3[col].strip().lower() == "equity":
                eq_col = col
                break

        if eq_col is not None:
            g_low = grp.lower()
            if "net investment" in g_low:
                slices.append((grp, eq_col))
            elif "auc" in g_low:
                closing_auc_col = eq_col
                parsed = _parse_period_end_date(grp)
                if parsed:
                    report_date = parsed
        idx = end

    return slices, closing_auc_col, report_date


def parse_nsdl_sector_report(html: str) -> NsdlSectorReport | None:
    """Parse a static NSDL fortnightly HTML table using dynamic colspan header resolution."""
    soup = BeautifulSoup(html, "html.parser")
    tbl = soup.find("table")
    if tbl is None:
        return None
    rows = tbl.find_all("tr")
    net_cols, auc_col, report_date = _locate_inr_equity_columns(rows)
    if not net_cols:
        return None

    per_slice_flows: dict[str, dict[str, float]] = {lbl: {} for lbl, _ in net_cols}
    per_slice_totals: dict[str, float] = {lbl: 0.0 for lbl, _ in net_cols}
    closing_auc: dict[str, float] = {}
    grand_closing_auc = 0.0

    for tr in rows[4:]:
        vals = [td.get_text(" ", strip=True) for td in tr.find_all(["th", "td"])]
        if len(vals) < 3:
            continue
        sr = vals[0].strip()
        sec_name = vals[1].strip()
        if not sec_name:
            continue
        is_grand_total = sec_name.lower() == "grand total"
        if not is_grand_total and not sr.isdigit():
            continue

        if auc_col is not None and auc_col < len(vals):
            auc_val = _parse_num(vals[auc_col])
            if auc_val is not None:
                if is_grand_total:
                    grand_closing_auc = auc_val
                else:
                    closing_auc[sec_name] = auc_val

        for lbl, col_idx in net_cols:
            if col_idx >= len(vals):
                continue
            flow_val = _parse_num(vals[col_idx])
            if flow_val is None:
                continue
            if is_grand_total:
                per_slice_totals[lbl] = flow_val
            else:
                per_slice_flows[lbl][sec_name] = flow_val

        if is_grand_total:
            break

    slices = tuple(
        NsdlFortnightSlice(
            label=lbl,
            end_date=_parse_period_end_date(lbl),
            grand_total_inr_cr=per_slice_totals[lbl],
            sector_flows_inr_cr=per_slice_flows[lbl],
        )
        for lbl, _ in net_cols
    )
    resolved_date = report_date or (slices[-1].end_date if slices else "")
    return NsdlSectorReport(
        report_date=resolved_date,
        slices=slices,
        closing_auc_inr_cr=closing_auc,
        grand_total_closing_auc_inr_cr=grand_closing_auc,
    )


def aggregate_nsdl_fortnights(
    reports: list[NsdlSectorReport],
    *,
    num_fortnights: int = 6,
) -> dict[str, Any]:
    """Deduplicate fortnight slices across reports and compute 15d/30d/90d sector flows."""
    by_period_key: dict[str, NsdlFortnightSlice] = {}
    ordered_reports = sorted(reports, key=lambda r: r.report_date, reverse=True)
    for rep in ordered_reports:
        for sl in rep.slices:
            key = sl.end_date or sl.label
            if key not in by_period_key:
                by_period_key[key] = sl

    ordered_slices = sorted(by_period_key.values(), key=lambda s: s.end_date, reverse=True)[:num_fortnights]
    if not ordered_slices or not ordered_reports:
        return {}

    latest_rep = ordered_reports[0]
    fpi_as_of = latest_rep.report_date or ordered_slices[0].end_date
    net_15d_total = round(ordered_slices[0].grand_total_inr_cr, 2)
    net_30d_total = round(sum(s.grand_total_inr_cr for s in ordered_slices[:2]), 2)
    net_90d_total = round(sum(s.grand_total_inr_cr for s in ordered_slices), 2)

    all_sectors = set(latest_rep.closing_auc_inr_cr)
    for sl in ordered_slices:
        all_sectors.update(sl.sector_flows_inr_cr)

    fpi_sectors: dict[str, dict[str, Any]] = {}
    for sec in sorted(all_sectors):
        if sec.lower() in ("sovereign", "others", "diversified", "forest materials"):
            continue
        mapping = NSDL_SECTOR_MAP.get(sec, {"canonical_sectors": (), "sub_sectors": ()})
        auc = round(float(latest_rep.closing_auc_inr_cr.get(sec, 0.0)), 2)
        f15 = round(float(ordered_slices[0].sector_flows_inr_cr.get(sec, 0.0)), 2)
        f30 = round(sum(float(s.sector_flows_inr_cr.get(sec, 0.0)) for s in ordered_slices[:2]), 2)
        f90 = round(sum(float(s.sector_flows_inr_cr.get(sec, 0.0)) for s in ordered_slices), 2)
        flow_pct = round((f90 / auc) * 100.0, 3) if auc > 0 else 0.0
        fpi_sectors[sec] = {
            "canonical_sectors": list(mapping["canonical_sectors"]),
            "sub_sectors": list(mapping["sub_sectors"]),
            "auc_inr_cr": auc,
            "net_15d_inr_cr": f15,
            "net_30d_inr_cr": f30,
            "net_90d_inr_cr": f90,
            "flow_pct_of_auc_90d": flow_pct,
        }

    return {
        "fpi_as_of": fpi_as_of,
        "fortnights_included": [s.end_date or s.label for s in ordered_slices],
        "net_fpi_equity_15d_inr_cr": net_15d_total,
        "net_fpi_equity_30d_inr_cr": net_30d_total,
        "net_fpi_equity_90d_inr_cr": net_90d_total,
        "grand_total_auc_inr_cr": round(float(latest_rep.grand_total_closing_auc_inr_cr), 2),
        "fpi_sectors": fpi_sectors,
    }


def fetch_nsdl_fpi_sector_flows(
    *,
    client: PoliteClient | None = None,
    num_fortnights: int = 6,
) -> dict[str, Any]:
    """Fetch NSDL fortnightly reports and return 90-day aggregate + sector flows."""
    http = client or PoliteClient(min_delay=0.8, timeout=25)
    sel_html = http.get_text(NSDL_SELECTION_URL)
    options = parse_nsdl_fortnightly_selection(sel_html)
    if not options:
        return {}

    reports: list[NsdlSectorReport] = []
    seen_periods: set[str] = set()
    # Fetch every 2nd option when consecutive reports cover non-overlapping months,
    # falling back to adjacent entries up to num_fortnights+2 fetches if dates overlap.
    for _, url in options[: num_fortnights + 2]:
        try:
            rep = parse_nsdl_sector_report(http.get_text(url))
        except Exception as exc:
            log.warning("Failed NSDL report fetch (%s): %s", url, exc)
            continue
        if rep is None:
            continue
        new_keys = {sl.end_date or sl.label for sl in rep.slices} - seen_periods
        if new_keys:
            reports.append(rep)
            seen_periods.update(new_keys)
        if len(seen_periods) >= num_fortnights:
            break

    return aggregate_nsdl_fortnights(reports, num_fortnights=num_fortnights)
