"""
Official RBI Sectoral Deployment of Bank Credit parser (HTML Bulletin + Press Release).

Subtask 4 of Quantitative Official India Feeds:
Reads Table 15 (Deployment by Major Sectors) & Table 16 (Industry-wise Deployment)
directly from ``www.rbi.org.in/Scripts/BS_ViewBulletin.aspx`` plus the fresher monthly
headline press release from ``Data_Sectoral_Deployment.aspx``, completely avoiding the
F5-protected ``rbidocs.rbi.org.in`` PDF/Excel host.
"""
from __future__ import annotations

import logging
import re
from datetime import datetime
from typing import Any
from urllib.parse import urljoin

from bs4 import BeautifulSoup

from indian_portfolio_agent.acquire.http import PoliteClient

log = logging.getLogger(__name__)

RBI_BULLETIN_URL = "https://www.rbi.org.in/Scripts/BS_ViewBulletin.aspx"
RBI_SECTORAL_INDEX_URL = "https://www.rbi.org.in/Scripts/Data_Sectoral_Deployment.aspx"
RBI_SCRIPTS_BASE = "https://www.rbi.org.in/Scripts/"

_NUM_PREFIX_RE = re.compile(r"^(?:I{1,3}\.|[0-9]+(?:\.[0-9]+)*\.?)\s+")
_FOOTNOTE_SUFFIX_RE = re.compile(r"\s+(?:\d+|of which,)$", re.I)

# Normalized label -> canonical sectors & sub_sectors
RBI_CREDIT_SECTOR_MAP: dict[str, dict[str, tuple[str, ...]]] = {
    "Non-food Credit": {"canonical_sectors": (), "sub_sectors": ()},
    "Agriculture & Allied Activities": {"canonical_sectors": ("Agriculture",), "sub_sectors": ()},
    "Industry": {"canonical_sectors": ("Manufacturing",), "sub_sectors": ()},
    "Industry (Micro and Small, Medium and Large)": {"canonical_sectors": ("Manufacturing",), "sub_sectors": ()},
    "Industries (2.1 to 2.19)": {"canonical_sectors": ("Manufacturing",), "sub_sectors": ()},
    "Micro and Small": {"canonical_sectors": ("MSME",), "sub_sectors": ()},
    "Services": {"canonical_sectors": ("Services (General)",), "sub_sectors": ()},
    "Transport Operators": {"canonical_sectors": ("Logistics & Transport",), "sub_sectors": ("logistics_ports",)},
    "Computer Software": {"canonical_sectors": ("Digital & IT Services",), "sub_sectors": ("it_services_erd",)},
    "Tourism, Hotels & Restaurants": {"canonical_sectors": ("Tourism & Hospitality",), "sub_sectors": ()},
    "Aviation": {"canonical_sectors": ("Aviation",), "sub_sectors": ("aviation_airports",)},
    "Commercial Real Estate": {"canonical_sectors": ("Housing & Real Estate",), "sub_sectors": ("real_estate_developers",)},
    "Non-Banking Financial Companies (NBFCs)": {
        "canonical_sectors": ("Banking & Finance", "Capital Markets"),
        "sub_sectors": ("nbfc_credit", "exchanges_wealth_amc"),
    },
    "Housing Finance Companies (HFCs)": {
        "canonical_sectors": ("Banking & Finance", "Housing & Real Estate"),
        "sub_sectors": ("housing_finance",),
    },
    "Housing": {
        "canonical_sectors": ("Housing & Real Estate", "Banking & Finance"),
        "sub_sectors": ("housing_finance", "real_estate_developers"),
    },
    "Vehicle Loans": {
        "canonical_sectors": ("Automotive", "Banking & Finance"),
        "sub_sectors": ("auto_oems", "nbfc_credit"),
    },
    "Consumer Durables": {"canonical_sectors": ("Consumer Goods",), "sub_sectors": ("consumer_fmcg_durables",)},
    "Mining & Quarrying (incl. Coal)": {"canonical_sectors": ("Coal & Mining",), "sub_sectors": ("coal_mining",)},
    "Food Processing": {"canonical_sectors": ("Food Processing",), "sub_sectors": ()},
    "Textiles": {"canonical_sectors": ("Textiles & Apparel",), "sub_sectors": ("apparel_textile_exporters",)},
    "Petroleum, Coal Products & Nuclear Fuels": {"canonical_sectors": ("Oil & Gas",), "sub_sectors": ("oil_gas_energy",)},
    "Chemicals & Chemical Products": {"canonical_sectors": ("Manufacturing",), "sub_sectors": ("specialty_chemicals",)},
    "Fertiliser": {"canonical_sectors": ("Agriculture", "Manufacturing"), "sub_sectors": ()},
    "Drugs & Pharmaceuticals": {
        "canonical_sectors": ("Pharmaceuticals",),
        "sub_sectors": ("cdmo_api_pharma", "pharma_formulations"),
    },
    "Cement & Cement Products": {"canonical_sectors": ("Infrastructure",), "sub_sectors": ("epc_construction_materials",)},
    "Basic Metal & Metal Product": {"canonical_sectors": ("Steel & Metals",), "sub_sectors": ("metals_mining",)},
    "Iron & Steel": {"canonical_sectors": ("Steel & Metals",), "sub_sectors": ("metals_mining",)},
    "All Engineering": {
        "canonical_sectors": ("Manufacturing", "Defence"),
        "sub_sectors": ("industrial_precision_mfg", "capital_goods_grid_power", "defence_aerospace"),
    },
    "Electronics": {"canonical_sectors": ("Manufacturing",), "sub_sectors": ("electronics_ems",)},
    "Vehicles, Vehicle Parts & Transport Equipment": {
        "canonical_sectors": ("Automotive",),
        "sub_sectors": ("auto_oems", "auto_components"),
    },
    "Construction": {"canonical_sectors": ("Infrastructure",), "sub_sectors": ("epc_construction_materials",)},
    "Infrastructure": {
        "canonical_sectors": ("Infrastructure", "Energy & Power", "Telecom"),
        "sub_sectors": ("epc_construction_materials", "power_transmission", "telecom_infra"),
    },
    "Power": {
        "canonical_sectors": ("Energy & Power",),
        "sub_sectors": ("power_generation_renewables", "power_transmission"),
    },
}


def _clean_rbi_label(raw: str) -> str:
    txt = re.sub(r"\s+", " ", raw).strip()
    txt = _NUM_PREFIX_RE.sub("", txt).strip()
    # Strip trailing footnote digits/clauses like "Non-Banking Financial Companies (NBFCs) 2 of which,"
    txt = re.sub(r"\s+\d+\s+of\s+which,?\s*$", "", txt, flags=re.I)
    txt = _FOOTNOTE_SUFFIX_RE.sub("", txt).strip()
    return txt


def _to_float(raw: str) -> float | None:
    cleaned = raw.replace(",", "").replace("%", "").strip()
    if not cleaned or cleaned in ("-", "--", "NA", ".."):
        return None
    try:
        return float(cleaned)
    except ValueError:
        return None


def _parse_rbi_col_date(year_str: str, day_str: str) -> str:
    yr_m = re.search(r"(20\d{2})", year_str)
    if not yr_m:
        return ""
    cleaned_day = re.sub(r"\.", "", day_str).strip()
    cleaned_day = re.sub(r"\s+", " ", cleaned_day)
    for fmt in ("%b %d %Y", "%B %d %Y"):
        try:
            return datetime.strptime(f"{cleaned_day} {yr_m.group(1)}", fmt).date().isoformat()
        except ValueError:
            continue
    return ""


def _parse_rbi_release_date(text: str) -> str:
    m = re.search(r"(?:fortnight\s+ended|ended)\s+([A-Za-z]+\s+\d{1,2},\s+20\d{2})", text, re.I)
    if not m:
        m = re.search(r"Date\s*:\s*([A-Za-z]{3,9}\.?\s+\d{1,2},\s+20\d{2})", text, re.I)
    if not m:
        return ""
    cleaned = re.sub(r"\.", "", m.group(1)).strip()
    for fmt in ("%B %d, %Y", "%b %d, %Y"):
        try:
            return datetime.strptime(cleaned, fmt).date().isoformat()
        except ValueError:
            continue
    return ""


def parse_rbi_bulletin_credit_table(html: str) -> tuple[str, dict[str, dict[str, Any]]]:
    """Parse RBI Bulletin Table 15/16 HTML into normalized industry credit metrics."""
    soup = BeautifulSoup(html, "html.parser")
    tables = soup.find_all("table")
    if not tables:
        return "", {}
    tbl = max(tables, key=lambda t: len(t.find_all("tr")))
    rows = tbl.find_all("tr")

    # Locate the 'Y-o-Y' header row & extract column dates from R06/R07 pattern
    year_row: list[str] = []
    day_row: list[str] = []
    data_start = 0
    for idx, tr in enumerate(rows[:15]):
        cols = [td.get_text(" ", strip=True) for td in tr.find_all(["th", "td"])]
        joined = " ".join(cols).lower()
        if "financial year so far" in joined and "y-o-y" in joined:
            year_row = cols
        elif cols and len(cols) >= 5 and re.search(r"(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)", joined, re.I):
            day_row = cols
        elif cols and len(cols) >= 6 and _to_float(cols[-1]) is not None and _to_float(cols[1]) is not None:
            data_start = idx
            break

    as_of = ""
    if day_row and year_row:
        yr_tokens = [c for c in year_row if re.fullmatch(r"20\d{2}", c.strip())]
        day_tokens = [
            c for c in day_row
            if re.fullmatch(r"[A-Za-z]{3,9}\.?\s*\d{1,2}", c.strip())
        ]
        if yr_tokens and day_tokens:
            as_of = _parse_rbi_col_date(yr_tokens[-1], day_tokens[-1])

    parsed: dict[str, dict[str, Any]] = {}
    for tr in rows[data_start:]:
        cols = [td.get_text(" ", strip=True) for td in tr.find_all(["th", "td"])]
        if len(cols) < 7:
            continue
        label = _clean_rbi_label(cols[0])
        if label not in RBI_CREDIT_SECTOR_MAP:
            continue
        prev_mo = _to_float(cols[3])
        curr_out = _to_float(cols[4])
        fy_pct = _to_float(cols[5])
        yoy_pct = _to_float(cols[6])
        if yoy_pct is None:
            continue
        mom_pct = round(((curr_out / prev_mo) - 1.0) * 100.0, 2) if (curr_out and prev_mo and prev_mo > 0) else None
        mapping = RBI_CREDIT_SECTOR_MAP[label]
        parsed[label] = {
            "canonical_sectors": list(mapping["canonical_sectors"]),
            "sub_sectors": list(mapping["sub_sectors"]),
            "as_of": as_of,
            "outstanding_inr_cr": round(curr_out, 1) if curr_out is not None else None,
            "mom_pct": mom_pct,
            "fy_growth_pct": round(fy_pct, 2) if fy_pct is not None else None,
            "yoy_pct": round(yoy_pct, 2),
        }
    return as_of, parsed


def parse_rbi_sectoral_press_release(html: str) -> dict[str, Any]:
    """Parse RBI's fresher monthly Sectoral Deployment press release for headline YoY."""
    soup = BeautifulSoup(html, "html.parser")
    text = re.sub(r"\s+", " ", soup.get_text(" ", strip=True))
    as_of = _parse_rbi_release_date(text)

    def _find_yoy(pat: str) -> float | None:
        m = re.search(pat, text, re.I)
        return round(float(m.group(1)), 2) if m else None

    headline = _find_yoy(r"non-food\s+bank\s+credit(?:\s+\d+)?\s+grew\s+by\s+(-?\d+(?:\.\d+)?)\s*per\s*cent")
    agri = _find_yoy(r"agriculture\s+and\s+allied\s+activities\s+registered\s+a\s+y-o-y\s+growth\s+of\s+(-?\d+(?:\.\d+)?)\s*per\s*cent")
    industry = _find_yoy(r"credit\s+to\s+industry\s+recorded\s+a\s+y-o-y\s+growth\s+of\s+(-?\d+(?:\.\d+)?)\s*per\s*cent")
    services = _find_yoy(r"credit\s+to\s+services\s+sector\s+registered\s+a\s+y-o-y\s+growth\s+of\s+(-?\d+(?:\.\d+)?)\s*per\s*cent")
    personal = _find_yoy(r"personal\s+loans\s+segment\s+recorded\s+a\s+y-o-y\s+growth\s+of\s+(-?\d+(?:\.\d+)?)\s*per\s*cent")

    return {
        "as_of": as_of,
        "non_food_yoy_pct": headline,
        "pillars": {
            k: v for k, v in (
                ("Agriculture & Allied Activities", agri),
                ("Industry", industry),
                ("Services", services),
                ("Personal Loans", personal),
            )
            if v is not None
        },
    }


def _discover_rbi_credit_urls(http: PoliteClient) -> tuple[list[str], str | None]:
    bulletin_urls: list[str] = []
    try:
        bhtml = http.get_text(RBI_BULLETIN_URL)
        bsoup = BeautifulSoup(bhtml, "html.parser")
        for a in bsoup.find_all("a", href=True):
            txt = a.get_text(" ", strip=True)
            href = a["href"].strip()
            if "BS_ViewBulletin.aspx?Id=" in href and (
                "Deployment of Gross Bank Credit by Major Sectors" in txt
                or "Industry-wise Deployment of Gross Bank Credit" in txt
            ):
                bulletin_urls.append(urljoin(RBI_SCRIPTS_BASE, href))
    except Exception as exc:
        log.warning("RBI Bulletin discovery failed: %s", exc)

    latest_pr_url: str | None = None
    try:
        shtml = http.get_text(RBI_SECTORAL_INDEX_URL)
        ssoup = BeautifulSoup(shtml, "html.parser")
        for a in ssoup.find_all("a", href=True):
            href = a["href"].strip()
            if "BS_PressReleaseDisplay.aspx?prid=" in href:
                latest_pr_url = urljoin(RBI_SCRIPTS_BASE, href)
                break
    except Exception as exc:
        log.warning("RBI Sectoral index discovery failed: %s", exc)

    return list(dict.fromkeys(bulletin_urls)), latest_pr_url


def fetch_rbi_sectoral_credit(*, client: PoliteClient | None = None) -> dict[str, Any]:
    """Fetch RBI Bulletin Tables 15 & 16 plus freshest Sectoral Deployment release."""
    http = client or PoliteClient(min_delay=1.5, timeout=25)
    bulletin_urls, pr_url = _discover_rbi_credit_urls(http)

    sectors: dict[str, dict[str, Any]] = {}
    bulletin_as_of = ""
    for url in bulletin_urls:
        try:
            as_of, tbl_data = parse_rbi_bulletin_credit_table(http.get_text(url))
            if as_of > bulletin_as_of:
                bulletin_as_of = as_of
            sectors.update(tbl_data)
        except Exception as exc:
            log.warning("RBI Bulletin table fetch failed (%s): %s", url, exc)

    pr_data: dict[str, Any] = {}
    if pr_url:
        try:
            pr_data = parse_rbi_sectoral_press_release(http.get_text(pr_url))
        except Exception as exc:
            log.warning("RBI Sectoral release fetch failed (%s): %s", pr_url, exc)

    headline_as_of = str(pr_data.get("as_of") or bulletin_as_of)
    headline_yoy = pr_data.get("non_food_yoy_pct")
    if headline_yoy is None and "Non-food Credit" in sectors:
        headline_yoy = sectors["Non-food Credit"].get("yoy_pct")

    if pr_data.get("pillars"):
        pr_as_of = str(pr_data.get("as_of") or headline_as_of)
        for p_name, p_yoy in pr_data["pillars"].items():
            target = p_name if p_name != "Industry" or "Industry" in sectors else "Industry (Micro and Small, Medium and Large)"
            if target in sectors:
                sectors[target]["yoy_pct"] = p_yoy
                sectors[target]["as_of"] = pr_as_of

    # Remove headline wrapper from sector buckets dict
    sectors.pop("Non-food Credit", None)
    if not sectors and headline_yoy is None:
        return {}

    return {
        "rbi_credit_as_of": headline_as_of,
        "rbi_bulletin_as_of": bulletin_as_of,
        "india_credit_growth_yoy_pct": headline_yoy,
        "rbi_credit_sectors": sectors,
    }
