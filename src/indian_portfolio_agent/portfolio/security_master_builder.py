"""
Deterministic Nifty-500 / NSE Industry -> Canonical Sector & Archetype mapper.

Phase 1 Increment 1A (docs/b2b_macro_diagnostic_prd.md):
Converts official NSE index constituent CSVs (e.g. ``ind_nifty500list.csv``)
into ``security_master.csv`` rows while preserving curated human overrides.
"""
from __future__ import annotations

import csv
import io
import re
from dataclasses import dataclass
from pathlib import Path

from indian_portfolio_agent.analysis.company_scorecard import (
    ARCHETYPES,
    default_archetype_for_sector,
)
from indian_portfolio_agent.store.sector_map import UNMAPPED_SECTOR

# Broad AMFI / NSE "Industry" column -> Canonical 35 Sector
_NSE_INDUSTRY_MAP: dict[str, str] = {
    "financial services": "Banking & Finance",
    "information technology": "Digital & IT Services",
    "healthcare": "Pharmaceuticals",
    "capital goods": "Manufacturing",
    "chemicals": "Manufacturing",
    "automobile and auto components": "Automotive",
    "fast moving consumer goods": "Consumer Goods",
    "oil gas & consumable fuels": "Oil & Gas",
    "oil, gas & consumable fuels": "Oil & Gas",
    "metals & mining": "Steel & Metals",
    "power": "Energy & Power",
    "utilities": "Energy & Power",
    "construction": "Infrastructure",
    "construction materials": "Infrastructure",
    "consumer durables": "Consumer Goods",
    "consumer services": "Services (General)",
    "telecommunication": "Telecom",
    "realty": "Housing & Real Estate",
    "textiles": "Textiles & Apparel",
    "media entertainment & publication": "Media & Entertainment",
    "media, entertainment & publication": "Media & Entertainment",
    "services": "Services (General)",
    "forest materials": "Agriculture",
    "diversified": "Manufacturing",
}

# Granular keyword refinements checked against (basic_industry + company_name)
_GRANULAR_SECTOR_RULES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\b(aerospace|defen[cs]e|shipbuild|ordnance)\b", re.I), "Defence"),
    (re.compile(r"\b(exchange|stock\s*brok|capital\s*market|depository|amc|asset\s*management|wealth\s*management|ratings)\b", re.I), "Capital Markets"),
    (re.compile(r"\b(insurance|life\s+insur|general\s+insur|reinsur)\b", re.I), "Insurance"),
    (re.compile(r"\b(hospital|diagnostic|medical\s*equip|healthcare\s*service)\b", re.I), "Healthcare"),
    (re.compile(r"\b(pharma|biotech|api\s|formulation|cdmo)\b", re.I), "Pharmaceuticals"),
    (re.compile(r"\b(airline|aviation|airport)\b", re.I), "Aviation"),
    (re.compile(r"\b(water\s+treatment|water\s+management|wastewater)\b", re.I), "Water & Sanitation"),
    (re.compile(r"\b(transport|logistics|shipping|port|freight|courier|railways?)\b", re.I), "Logistics & Transport"),
    (re.compile(r"\b(hotel|resort|tourism|hospitality|restaurant|qsr)\b", re.I), "Tourism & Hospitality"),
    (re.compile(r"\b(food\s+process|sugar|dairy|packaged\s+food|beverage|brewer|distiller)\b", re.I), "Food Processing"),
    (re.compile(r"\b(agro|fertilizer|pesticide|seed|agricult)\b", re.I), "Agriculture"),
    (re.compile(r"\b(coal|mining)\b", re.I), "Coal & Mining"),
    (re.compile(r"\b(telecom|tower|broadband)\b", re.I), "Telecom"),
    (re.compile(r"\b(e-commerce|digital|fintech|internet|software|it\s+service|zomato|swiggy|eternal)\b", re.I), "Digital & IT Services"),
)

_INFRA_EPC_HINT_RE = re.compile(
    r"\b(epc|power\s*gen|power\s*trans|solar|renewable|grid|engineering|construction|rail|metro|water|ship|bharat\s*elec)\b",
    re.I,
)
_CONSUMER_PLATFORM_HINT_RE = re.compile(
    r"\b(exchange|energy\s*exc|facility\s*mgmt|retail|hospital|diagnostic|qsr|e-commerce|platform|jewel)\b",
    re.I,
)


@dataclass(frozen=True)
class SecurityMasterBuildResult:
    rows: tuple[dict[str, str], ...]
    total_rows: int
    mapped_count: int
    unmapped_count: int
    preserved_overrides: int


_SUB_SECTOR_RULES: tuple[tuple[re.Pattern[str], str, str], ...] = (
    # Specialty Chemicals vs Commodity
    (
        re.compile(
            r"\b(chemical|chem\b|fluor|nitro|phenol|alkyl|amine|fineotex|himadri|aarti\s+ind|deepak\s+nit|aether|navin|srf|atul|vinati|clean\s+science|neogen|pcbl|alkyl\s+amines)\b",
            re.I,
        ),
        "specialty_chemicals",
        "upstream_producer",
    ),
    # CDMO / API / Biotech vs Domestic Formulations
    (
        re.compile(
            r"\b(cdmo|crams|biotech|biologics|peptide|syngene|divi|laurus|neuland|concord|supriya|solara|aarti\s+pharma|bajaj\s+health|natco|biocon|anthem|sai\s+life|acutaas)\b",
            re.I,
        ),
        "cdmo_api_pharma",
        "exporter",
    ),
    (
        re.compile(r"\b(hospital|diagnostic|apollo\s+hosp|max\s+health|fortis|narayana|metropolis|lal\s+path|aster)\b", re.I),
        "hospitals_diagnostics",
        "domestic_platform",
    ),
    # Defence & Aerospace Precision
    (
        re.compile(r"\b(aerospace|defen[cs]e|shipbuild|mazagon|garden\s+reach|cochin\s+ship|bharat\s+elec\w*|hindustan\s+aero\w*|bharat\s+dyn\w*|data\s+pattern\w*|mtar|azad|unimech|nibe|zen\s+tech\w*|ordnance)\b", re.I),
        "defence_aerospace",
        "domestic_platform",
    ),
    # Capital Markets Platforms & Wealth
    (
        re.compile(r"\b(exchange|bse\s+ltd|mcx|multi\s+commodity|cdsl|cams|kfin\w*|indian\s+energy\s+exc\w*|motilal|angel|nuvama|amc|asset\s+mgmt|360\s+one|anand\s+rathi|wealth|depository)\b", re.I),
        "exchanges_wealth_amc",
        "domestic_platform",
    ),
    # Banking & Finance granular splits
    (
        re.compile(r"\b(housing\s+fin|aadhar\s+hous|aavas|aptus|can\s+fin|home\s+first|lic\s+hous|pnb\s+hous)\b", re.I),
        "housing_finance",
        "domestic_platform",
    ),
    (
        re.compile(r"\b(bank|hdfc\s+bank|icici\s+bank|axis\s+bank|kotak\s+mahindra|state\s+bank|indusind|au\s+small|federal\s+bank|bandhan)\b", re.I),
        "banks",
        "domestic_platform",
    ),
    # Electronics EMS vs Grid/Power CapGoods vs Precision Engineering
    (
        re.compile(r"\b(ems|dixon|amber\s+ent|syrma|kaynes|avalon|cyient\s+dlm|pg\s+electro|tejas\s+net|semicon)\b", re.I),
        "electronics_ems",
        "domestic_platform",
    ),
    (
        re.compile(
            r"\b(abb|siemens|hitachi|voltamp|transformer\w*|cg\s+power|polycab|kei\s+ind|havells|suzlon|inox\s+wind|waaree|premier\s+energ\w*|techno\s+elec\w*|genus\s+power|apar|triveni\s+turb\w*|bhel|grid|substation|smart\s*meter\w*)\b",
            re.I,
        ),
        "capital_goods_grid_power",
        "upstream_producer",
    ),
    (
        re.compile(
            r"\b(kirloskar|cummins|thermax|timken|schaeffler|skf|elgi|aia\s+eng|venus\s+pipes|apl\s+apollo|ratnamani|pipe|tube|precision|gear|forging)\b",
            re.I,
        ),
        "industrial_precision_mfg",
        "upstream_producer",
    ),
    # Consumer Internet Platforms vs IT Services
    (
        re.compile(r"\b(eternal|zomato|swiggy|paytm|one\s*97|pb\s+fintech|nykaa|fsn|info\s+edge|indiamart|delhivery|ixigo|fintech|e-?commerce)\b", re.I),
        "consumer_internet_platforms",
        "domestic_platform",
    ),
    # Textiles & Apparel Exporters
    (
        re.compile(r"\b(pearl\s+global|gokaldas|k\.?p\.?r|vardhman|trident|welspun|page\s+ind|apparel|garment|textile)\b", re.I),
        "apparel_textile_exporters",
        "exporter",
    ),
    # Water & Power Utilities
    (
        re.compile(r"\b(wabag|water\s+treatment|wastewater|desalination)\b", re.I),
        "water_treatment_epc",
        "domestic_platform",
    ),
    (
        re.compile(r"\b(powergrid|power\s+grid|adani\s+energy\s+sol|transmission)\b", re.I),
        "power_transmission",
        "domestic_platform",
    ),
    # Auto OEMs vs Components
    (
        re.compile(r"\b(pricol|amara\s+raja|exide|sona\s+blw|bharat\s+forge|sansera|motherson|uno\s+minda|endurance|bosch|tyre|auto\s+comp|battery)\b", re.I),
        "auto_components",
        "exporter",
    ),
)

_DEFAULT_SUB_SECTOR_BY_CANONICAL: dict[str, tuple[str, str]] = {
    "Banking & Finance": ("nbfc_credit", "domestic_platform"),
    "Capital Markets": ("exchanges_wealth_amc", "domestic_platform"),
    "Insurance": ("insurance", "domestic_platform"),
    "Defence": ("defence_aerospace", "domestic_platform"),
    "Pharmaceuticals": ("pharma_formulations", "exporter"),
    "Healthcare": ("hospitals_diagnostics", "domestic_platform"),
    "Digital & IT Services": ("it_services_erd", "exporter"),
    "Manufacturing": ("industrial_precision_mfg", "upstream_producer"),
    "Energy & Power": ("power_generation_renewables", "domestic_platform"),
    "Infrastructure": ("epc_construction_materials", "domestic_platform"),
    "Water & Sanitation": ("water_treatment_epc", "domestic_platform"),
    "Automotive": ("auto_oems", "domestic_platform"),
    "Consumer Goods": ("consumer_fmcg_durables", "domestic_platform"),
    "Services (General)": ("consumer_retail_services", "domestic_platform"),
    "Steel & Metals": ("metals_mining", "upstream_producer"),
    "Oil & Gas": ("oil_gas_energy", "upstream_producer"),
    "Housing & Real Estate": ("real_estate_developers", "domestic_platform"),
    "Telecom": ("telecom_infra", "domestic_platform"),
    "Textiles & Apparel": ("apparel_textile_exporters", "exporter"),
    "Media & Entertainment": ("media_exhibition", "domestic_platform"),
    "Logistics & Transport": ("logistics_ports", "domestic_platform"),
    "Agriculture": ("agro_inputs", "domestic_platform"),
    "Food Processing": ("packaged_food_beverages", "domestic_platform"),
    "Coal & Mining": ("coal_mining", "upstream_producer"),
    "Aviation": ("aviation_airports", "domestic_platform"),
    "Tourism & Hospitality": ("hotels_hospitality", "domestic_platform"),
}


def infer_sub_sector_and_role(
    canonical_sector: str,
    *,
    nse_industry: str = "",
    basic_industry: str = "",
    name: str = "",
) -> tuple[str, str]:
    """Deterministically infer granular ``(sub_sector, value_chain_role)``."""
    blob = f"{nse_industry} {basic_industry} {name}".strip()
    for pat, sub_sec, role in _SUB_SECTOR_RULES:
        if pat.search(blob):
            # Override role for India-heavy auto battery/domestic players if needed, keep clean default
            return sub_sec, role
    if canonical_sector == "Manufacturing" and "chemical" in nse_industry.strip().lower():
        return "specialty_chemicals", "upstream_producer"
    return _DEFAULT_SUB_SECTOR_BY_CANONICAL.get(canonical_sector, ("general_equity", "all"))


def map_nse_industry(
    industry: str,
    *,
    basic_industry: str = "",
    name: str = "",
) -> tuple[str, str]:
    """Deterministically map NSE industry/name metadata -> ``(canonical_sector, archetype)``."""
    detail_blob = f"{basic_industry} {name}".strip()
    sector = UNMAPPED_SECTOR

    for pattern, target in _GRANULAR_SECTOR_RULES:
        if pattern.search(detail_blob):
            sector = target
            break

    if sector == UNMAPPED_SECTOR:
        sector = _NSE_INDUSTRY_MAP.get(industry.strip().lower(), UNMAPPED_SECTOR)

    archetype = default_archetype_for_sector(sector)
    if sector == "Energy & Power" and _INFRA_EPC_HINT_RE.search(detail_blob):
        archetype = "infra_epc_psu"
    elif sector in {"Services (General)", "Healthcare"} and _CONSUMER_PLATFORM_HINT_RE.search(detail_blob):
        archetype = "consumer_platform"

    if archetype not in ARCHETYPES:
        archetype = default_archetype_for_sector(sector)
    return sector, archetype


def build_security_master_from_nifty500(
    raw_csv_bytes: bytes,
    *,
    existing_master: dict[str, dict[str, str]] | None = None,
    preserve_existing: bool = True,
) -> SecurityMasterBuildResult:
    """Parse an NSE Nifty-500 style CSV into normalized ``security_master.csv`` rows."""
    text = raw_csv_bytes.decode("utf-8-sig").strip()
    if not text:
        raise ValueError("Empty Nifty-500 CSV payload.")

    reader = csv.DictReader(io.StringIO(text))
    if not reader.fieldnames:
        raise ValueError("Missing CSV header row.")

    by_isin: dict[str, dict[str, str]] = {}
    preserved = 0

    def _pick(row: dict[str, str], *keys: str) -> str:
        lowered = {str(k).strip().lower(): str(v or "").strip() for k, v in row.items() if k}
        for key in keys:
            val = lowered.get(key.lower(), "")
            if val:
                return val
        return ""

    for raw_row in reader:
        isin = _pick(raw_row, "isin code", "isin", "isin_code").upper()
        if not isin:
            continue
        name = _pick(raw_row, "company name", "name", "security name") or isin
        symbol = _pick(raw_row, "symbol", "ticker")
        industry = _pick(raw_row, "industry", "macro economic sector", "sector")
        basic_industry = _pick(raw_row, "basic industry", "sub industry", "sub_sector")

        if preserve_existing and existing_master and isin in existing_master:
            cur = existing_master[isin]
            sector = cur.get("canonical_sector") or UNMAPPED_SECTOR
            arch = cur.get("archetype") or default_archetype_for_sector(sector)
            sub_sec = cur.get("sub_sector") or ""
            role = cur.get("value_chain_role") or ""
            preserved += 1
        else:
            sector, arch = map_nse_industry(industry, basic_industry=basic_industry, name=name)
            sub_sec = ""
            role = ""

        if not sub_sec or not role:
            auto_sub, auto_role = infer_sub_sector_and_role(
                sector, nse_industry=industry, basic_industry=basic_industry, name=name
            )
            sub_sec = sub_sec or auto_sub
            role = role or auto_role

        by_isin[isin] = {
            "isin": isin,
            "symbol": symbol,
            "name": name,
            "canonical_sector": sector,
            "archetype": arch,
            "nse_industry": industry,
            "sub_sector": sub_sec,
            "value_chain_role": role,
        }

    # Include any manually curated entries not present in the Nifty-500 CSV
    if preserve_existing and existing_master:
        for isin, cur in existing_master.items():
            key = isin.strip().upper()
            if key and key not in by_isin:
                sec = cur.get("canonical_sector") or UNMAPPED_SECTOR
                ind = cur.get("nse_industry") or ""
                cname = cur.get("name") or key
                auto_sub, auto_role = infer_sub_sector_and_role(
                    sec, nse_industry=ind, name=cname
                )
                by_isin[key] = {
                    "isin": key,
                    "symbol": cur.get("symbol", ""),
                    "name": cname,
                    "canonical_sector": sec,
                    "archetype": cur.get("archetype") or default_archetype_for_sector(sec),
                    "nse_industry": ind,
                    "sub_sector": cur.get("sub_sector") or auto_sub,
                    "value_chain_role": cur.get("value_chain_role") or auto_role,
                }

    rows = tuple(sorted(by_isin.values(), key=lambda r: (r["name"], r["isin"])))
    mapped = sum(1 for r in rows if r["canonical_sector"] != UNMAPPED_SECTOR)
    unmapped = len(rows) - mapped
    return SecurityMasterBuildResult(
        rows=rows,
        total_rows=len(rows),
        mapped_count=mapped,
        unmapped_count=unmapped,
        preserved_overrides=preserved,
    )


def enrich_security_master_csv(path: Path, *, recompute: bool = False) -> SecurityMasterBuildResult:
    """Backfill ``sub_sector`` and ``value_chain_role`` on an existing ``security_master.csv``."""
    if not path.is_file():
        raise FileNotFoundError(f"Missing security_master.csv at {path}")
    with path.open("r", encoding="utf-8-sig") as f:
        raw_rows = list(csv.DictReader(f))

    enriched: list[dict[str, str]] = []
    preserved = 0
    for row in raw_rows:
        isin = str(row.get("isin") or "").strip().upper()
        if not isin:
            continue
        sec = str(row.get("canonical_sector") or UNMAPPED_SECTOR).strip()
        name = str(row.get("name") or isin).strip()
        ind = str(row.get("nse_industry") or "").strip()
        auto_sub, auto_role = infer_sub_sector_and_role(sec, nse_industry=ind, name=name)
        existing_sub = "" if recompute else str(row.get("sub_sector") or "").strip()
        existing_role = "" if recompute else str(row.get("value_chain_role") or "").strip()
        if existing_sub or existing_role:
            preserved += 1
        enriched.append({
            "isin": isin,
            "symbol": str(row.get("symbol") or "").strip().upper(),
            "name": name,
            "canonical_sector": sec,
            "archetype": str(row.get("archetype") or default_archetype_for_sector(sec)).strip(),
            "nse_industry": ind,
            "sub_sector": existing_sub or auto_sub,
            "value_chain_role": existing_role or auto_role,
        })

    rows = tuple(enriched)
    write_security_master_csv(rows, path)
    mapped = sum(1 for r in rows if r["canonical_sector"] != UNMAPPED_SECTOR)
    return SecurityMasterBuildResult(
        rows=rows,
        total_rows=len(rows),
        mapped_count=mapped,
        unmapped_count=len(rows) - mapped,
        preserved_overrides=preserved,
    )


def write_security_master_csv(rows: tuple[dict[str, str], ...] | list[dict[str, str]], dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "isin",
        "symbol",
        "name",
        "canonical_sector",
        "archetype",
        "nse_industry",
        "sub_sector",
        "value_chain_role",
    ]
    with dest.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fields})
    return dest
