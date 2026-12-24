"""
Official DGTR (Directorate General of Trade Remedies, dgtr.gov.in) acquirer.

Extracts active & recent anti-dumping, countervailing-duty (anti-subsidy),
safeguard, and sunset-review notifications from ``dgtr.gov.in/en``, classifies
affected Indian equity sectors & exporting countries (e.g. China PR), and
compiles deterministic ``PolicyClaim`` records via ``import_tariff_qco``.
"""
from __future__ import annotations

import logging
import re
from datetime import UTC, datetime
from typing import Any
from urllib.parse import urljoin

from bs4 import BeautifulSoup

from indian_portfolio_agent.acquire.http import PoliteClient
from indian_portfolio_agent.analysis.policy_claims import PolicyClaim, validate_policy_claim

log = logging.getLogger(__name__)

DGTR_BASE_URL = "https://www.dgtr.gov.in"
DGTR_HOME_URL = "https://www.dgtr.gov.in/en"
DGTR_AD_URL = "https://www.dgtr.gov.in/en/anti-dumping-investigation-in-india"

_EXCLUDE_HREF_PARTS = (
    "proforma",
    "questionnaire",
    "checklist",
    "node/",
)

_PDF_YM_RE = re.compile(r"/sites/default/files/(\d{4})-(\d{2})/", re.I)

_COUNTRY_PATTERNS: tuple[str, ...] = (
    "China PR",
    "European Union",
    "Korea RP",
    "Japan",
    "Taiwan",
    "Thailand",
    "Vietnam",
    "Indonesia",
    "Malaysia",
    "USA",
    "Russia",
    "Saudi Arabia",
)

# Product keyword rules -> (canonical_sector, sub_sector_slug, sub_theme)
# Order matters: specific pharma APIs before generic "acid" chemicals!
_SECTOR_RULES: tuple[tuple[tuple[str, ...], str, str, str], ...] = (
    (
        ("clavulanic", "amoxycillin", "amoxicillin", "penicillin", "paracetamol", "pharma", "api ", "ceftriaxone", "erythromycin"),
        "Pharmaceuticals",
        "pharma_api_cdmo",
        "dgtr_api_import_defence",
    ),
    (
        ("stainless steel", "flat products", "cold rolled", "hot rolled", "aluminium", "aluminum", "foil", "copper", "seamless", "guide rail", "elevator", "castings", "steel"),
        "Steel & Metals",
        "metals_mining",
        "dgtr_metals_dumping_shield",
    ),
    (
        ("nylon", "polyester", "viscose", "yarn", "fibre", "fiber", "fabric", "spandex"),
        "Textiles & Apparel",
        "textiles_apparel",
        "dgtr_textile_dumping_shield",
    ),
    (
        ("solar", "photovoltaic", "module", "polysilicon", "eva sheet", "wind"),
        "Energy & Power",
        "power_utilities_renewables",
        "dgtr_clean_energy_tariff",
    ),
    (
        ("mobile", "circuit board", "pcb", "display", "led", "semiconductor", "optical fiber"),
        "Manufacturing",
        "electronics_ems",
        "dgtr_electronics_trade_remedy",
    ),
    (
        ("rubber", "resin", "pvc", "chemical", "acid", "soda ash", "hydrosulphite", "cyanide", "titanium", "phenol", "acetone", "melamine", "polymer", "plastic"),
        "Manufacturing",
        "specialty_chemicals",
        "dgtr_chemical_trade_remedy",
    ),
)


def parse_dgtr_case_links(html: str, *, base_url: str = DGTR_BASE_URL) -> list[dict[str, str]]:
    """Extract unique investigation case links from DGTR landing / list pages."""
    if not html or not html.strip():
        return []
    soup = BeautifulSoup(html, "html.parser")
    seen_urls: set[str] = set()
    out: list[dict[str, str]] = []

    for a in soup.find_all("a", href=True):
        href = str(a["href"]).strip()
        href_l = href.lower()
        if not (
            "/anti-dumping-cases/" in href_l
            or "/countervailing-duty-investigation/" in href_l
            or "/safe-guard-investigation" in href_l
        ):
            continue
        if any(ex in href_l for ex in _EXCLUDE_HREF_PARTS):
            continue
        full_url = urljoin(base_url, href)
        if full_url in seen_urls:
            continue
        title = re.sub(r"\s+", " ", a.get_text(" ", strip=True))
        if len(title) < 12:
            continue
        seen_urls.add(full_url)
        out.append({"title": title, "url": full_url})
    return out


def classify_dgtr_sector(title: str) -> tuple[str, str, str]:
    """Map a DGTR investigation title to ``(canonical_sector, sub_sector_slug, sub_theme)``."""
    low = f" {re.sub(r'[^a-z0-9]+', ' ', (title or '').lower())} "
    for keywords, canon, sub_sec, sub_theme in _SECTOR_RULES:
        if any(k in low for k in keywords):
            return canon, sub_sec, sub_theme
    return "Manufacturing", "industrial_precision_mfg", "dgtr_industrial_trade_remedy"


def _detect_remedy_stage(text: str) -> tuple[str, int]:
    low = (text or "").lower()
    if "sunset review" in low or "ssr" in low:
        return "sunset_review", 2
    if "final finding" in low:
        return "final_findings", 2
    if "anti-subsidy" in low or "countervailing" in low or "cvd" in low:
        return "anti_subsidy_cvd", 2
    if "safeguard" in low:
        return "safeguard", 2
    return "initiation", 1


def _extract_countries(text: str) -> list[str]:
    found: list[str] = []
    low = (text or "").lower()
    for c in _COUNTRY_PATTERNS:
        if c.lower() in low and c not in found:
            found.append(c)
    if not found and "china" in low:
        found.append("China PR")
    return found


def _slugify(text: str, max_len: int = 36) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", (text or "").lower()).strip("-")
    return slug[:max_len].strip("-") or "case"


def parse_dgtr_case_detail(
    html: str,
    *,
    case_url: str,
    fallback_title: str = "",
    fallback_date: str | None = None,
) -> dict[str, Any]:
    """Extract normalized metadata, latest PDF date, countries, and sector classification."""
    soup = BeautifulSoup(html or "", "html.parser")
    today_iso = fallback_date or datetime.now(UTC).date().isoformat()

    # Best full untruncated title comes from <h1> or breadcrumb last segment or document title
    full_title = ""
    h1 = soup.find("h1")
    if h1:
        full_title = re.sub(r"\s+", " ", h1.get_text(" ", strip=True))
    if len(full_title) < len(fallback_title) or "..." in full_title:
        # Look for text matching "Home/ ..." inside page body
        body_txt = re.sub(r"\s+", " ", soup.get_text(" ", strip=True))
        m_crumb = re.search(
            r"Home\s*/\s*((?:Initiation|Anti-[Dd]umping|Anti-[Ss]ubsidy|Suo-[Mm]oto|Sunset|Safeguard)[^|]{20,260})",
            body_txt,
        )
        if m_crumb:
            cand = m_crumb.group(1).split(" Left Menu")[0].strip()
            if len(cand) > len(full_title.rstrip(".")):
                full_title = cand
    if not full_title or ("..." in full_title and len(fallback_title.rstrip(".")) >= len(full_title.rstrip("."))):
        full_title = fallback_title or case_url.rsplit("/", 1)[-1]

    pdf_months: list[str] = []
    for a in soup.find_all("a", href=True):
        m = _PDF_YM_RE.search(a["href"])
        if m:
            pdf_months.append(f"{m.group(1)}-{m.group(2)}-01")
    published_date = max(pdf_months) if pdf_months else today_iso

    combined = f"{full_title} {fallback_title}"
    remedy_type, stage = _detect_remedy_stage(combined)
    countries = _extract_countries(combined)
    canon_sec, sub_sec, sub_theme = classify_dgtr_sector(combined)

    return {
        "title": full_title.strip(),
        "url": case_url,
        "published_date": published_date,
        "remedy_type": remedy_type,
        "commitment_stage": stage,
        "countries": countries,
        "china_involved": any("china" in c.lower() for c in countries),
        "canonical_sector": canon_sec,
        "sub_sector": sub_sec,
        "sub_theme": sub_theme,
    }


def dgtr_cases_to_policy_claims(cases: list[dict[str, Any]]) -> list[PolicyClaim]:
    """Compile validated ``PolicyClaim`` records from normalized DGTR case dicts."""
    claims: list[PolicyClaim] = []
    seen_ids: set[str] = set()

    for item in cases:
        title = str(item.get("title") or "").strip()
        pub_date = str(item.get("published_date") or "").strip()
        if not title or not pub_date:
            continue

        slug = _slugify(item.get("url", "").rsplit("/", 1)[-1] or title, max_len=36)
        claim_id = f"dgtr-{pub_date[:7].replace('-', '')}-{slug}"
        if claim_id in seen_ids:
            continue
        seen_ids.add(claim_id)

        countries = item.get("countries") or []
        country_txt = ", ".join(countries) if countries else "subject exporting countries"
        remedy_txt = str(item.get("remedy_type") or "initiation").replace("_", " ")
        clusters = ["china_supply"] if item.get("china_involved") else []

        raw = {
            "claim_id": claim_id,
            "doc_id": f"dgtr:{slug}",
            "source_type": "dgtr_trade_remedy",
            "published_date": pub_date,
            "sector": item["canonical_sector"],
            "sub_theme": item["sub_theme"],
            "value_chain_role": "upstream_producer",
            "mechanism": "import_tariff_qco",
            "commitment_stage": int(item.get("commitment_stage") or 1),
            "direction": "tailwind",
            "magnitude_note": f"DGTR {remedy_txt} import shield vs {country_txt}.",
            "exact_quote": title,
            "affected_clusters": clusters,
            "time_horizon": "medium_1_3y",
            "valid_until": "",
            "supersedes_claim_id": "",
        }
        try:
            claims.append(validate_policy_claim(raw))
        except ValueError as exc:
            log.debug("Skipped DGTR claim %s: %s", claim_id, exc)
    return claims


def fetch_dgtr_trade_remedies(
    *,
    client: PoliteClient | None = None,
    max_cases: int = 12,
    as_of_date: str | None = None,
) -> dict[str, Any]:
    """Fetch recent DGTR cases politely, classify sectors/China PR, and compile claims."""
    http = client or PoliteClient()
    today_iso = as_of_date or datetime.now(UTC).date().isoformat()

    link_pool: list[dict[str, str]] = []
    seen_urls: set[str] = set()
    for list_url in (DGTR_AD_URL, DGTR_HOME_URL):
        try:
            html = http.get_text(list_url)
            for ln in parse_dgtr_case_links(html, base_url=DGTR_BASE_URL):
                if ln["url"] not in seen_urls:
                    seen_urls.add(ln["url"])
                    link_pool.append(ln)
        except Exception as exc:
            log.warning("DGTR listing fetch failed (%s): %s", list_url, exc)

    cases: list[dict[str, Any]] = []
    for ln in link_pool[:max_cases]:
        try:
            det_html = http.get_text(ln["url"])
            cases.append(
                parse_dgtr_case_detail(
                    det_html,
                    case_url=ln["url"],
                    fallback_title=ln["title"],
                    fallback_date=today_iso,
                )
            )
        except Exception as exc:
            log.debug("DGTR detail skipped (%s): %s", ln["url"], exc)
            # Fall back to headline-only classification using list title
            cases.append(
                parse_dgtr_case_detail(
                    "",
                    case_url=ln["url"],
                    fallback_title=ln["title"],
                    fallback_date=today_iso,
                )
            )

    claims = dgtr_cases_to_policy_claims(cases)
    sector_buckets: dict[str, dict[str, Any]] = {}
    for c in cases:
        key = c["sub_sector"]
        entry = sector_buckets.setdefault(
            key,
            {
                "canonical_sectors": [c["canonical_sector"]],
                "sub_sectors": [key],
                "case_count": 0,
                "china_case_count": 0,
                "latest_date": c["published_date"],
            },
        )
        entry["case_count"] += 1
        if c["china_involved"]:
            entry["china_case_count"] += 1
        if c["published_date"] > entry["latest_date"]:
            entry["latest_date"] = c["published_date"]

    latest_as_of = max((c["published_date"] for c in cases), default=today_iso)
    return {
        "dgtr_as_of": latest_as_of,
        "dgtr_cases_count": len(cases),
        "dgtr_china_cases_count": sum(1 for c in cases if c["china_involved"]),
        "dgtr_sectors": sector_buckets,
        "cases": cases,
        "claims": claims,
    }
