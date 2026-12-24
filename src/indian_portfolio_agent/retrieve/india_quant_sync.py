"""
Persistence & MacroIndicator sync helpers for official India sector quant datasets.

Subtasks 2–4:
Maintains ``data/india_sector_quant.yaml`` cleanly alongside deterministic upserts
into ``macro_indicators`` (``net_fpi_equity_90d_inr_cr``, ``india_cpi_yoy_pct``,
``india_credit_growth_yoy_pct``).
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml
from sqlalchemy.orm import Session

from indian_portfolio_agent.acquire.http import PoliteClient
from indian_portfolio_agent.acquire.sources.cga_capex import fetch_cga_union_capex
from indian_portfolio_agent.acquire.sources.dgtr_remedies import fetch_dgtr_trade_remedies
from indian_portfolio_agent.acquire.sources.mospi_iip import fetch_mospi_iip_sectors
from indian_portfolio_agent.acquire.sources.nsdl_fpi import fetch_nsdl_fpi_sector_flows
from indian_portfolio_agent.acquire.sources.rbi_sectoral_credit import fetch_rbi_sectoral_credit
from indian_portfolio_agent.retrieve.macro_sync import upsert_macro_rows
from indian_portfolio_agent.retrieve.policy_compiler import merge_and_save_policy_claims

INDIA_SECTOR_QUANT_FILENAME = "india_sector_quant.yaml"


@dataclass(frozen=True)
class IndiaQuantSyncResult:
    macro_upserted: int
    sector_buckets_updated: int
    as_of_date: str
    yaml_path: Path


def load_india_sector_quant(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    return raw if isinstance(raw, dict) else {}


def save_india_sector_quant(payload: dict[str, Any], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    rendered = yaml.safe_dump(payload, sort_keys=False, allow_unicode=True)
    path.write_text(rendered, encoding="utf-8")
    return path


def sync_nsdl_fpi_to_db(
    session: Session,
    *,
    data_dir: Path,
    client: PoliteClient | None = None,
    num_fortnights: int = 6,
) -> IndiaQuantSyncResult:
    """Fetch NSDL 90d FPI flows, upsert ``net_fpi_equity_90d_inr_cr``, and save YAML."""
    yaml_path = data_dir / INDIA_SECTOR_QUANT_FILENAME
    fpi_data = fetch_nsdl_fpi_sector_flows(client=client, num_fortnights=num_fortnights)
    if not fpi_data:
        return IndiaQuantSyncResult(0, 0, "", yaml_path)

    as_of = str(fpi_data.get("fpi_as_of") or "")
    macro_rows = []
    if fpi_data.get("net_fpi_equity_90d_inr_cr") is not None and as_of:
        macro_rows.append({
            "series_id": "net_fpi_equity_90d_inr_cr",
            "market": "IN",
            "obs_date": as_of,
            "published_at": as_of,
            "value": float(fpi_data["net_fpi_equity_90d_inr_cr"]),
            "unit": "INR Cr",
            "source": "NSDL:FPI_FORTNIGHTLY",
        })

    upserted = 0
    if macro_rows:
        upserted = upsert_macro_rows(session, macro_rows).upserted_count
        session.commit()

    existing = load_india_sector_quant(yaml_path)
    existing.update({
        "updated_at": datetime.now(UTC).isoformat(),
        "fpi_as_of": as_of,
        "fortnights_included": fpi_data.get("fortnights_included", []),
        "net_fpi_equity_15d_inr_cr": fpi_data.get("net_fpi_equity_15d_inr_cr"),
        "net_fpi_equity_30d_inr_cr": fpi_data.get("net_fpi_equity_30d_inr_cr"),
        "net_fpi_equity_90d_inr_cr": fpi_data.get("net_fpi_equity_90d_inr_cr"),
        "grand_total_auc_inr_cr": fpi_data.get("grand_total_auc_inr_cr"),
        "fpi_sectors": fpi_data.get("fpi_sectors", {}),
    })
    save_india_sector_quant(existing, yaml_path)
    return IndiaQuantSyncResult(
        macro_upserted=upserted,
        sector_buckets_updated=len(fpi_data.get("fpi_sectors", {})),
        as_of_date=as_of,
        yaml_path=yaml_path,
    )


def sync_mospi_iip_to_yaml(
    *,
    data_dir: Path,
    client: PoliteClient | None = None,
    ref_year: int | None = None,
) -> IndiaQuantSyncResult:
    """Fetch 2022-23 base MoSPI monthly IIP series and merge into ``india_sector_quant.yaml``."""
    yaml_path = data_dir / INDIA_SECTOR_QUANT_FILENAME
    iip_data = fetch_mospi_iip_sectors(client=client, ref_year=ref_year)
    if not iip_data:
        return IndiaQuantSyncResult(0, 0, "", yaml_path)

    as_of = str(iip_data.get("iip_as_of") or "")
    existing = load_india_sector_quant(yaml_path)
    existing.update({
        "updated_at": datetime.now(UTC).isoformat(),
        "iip_as_of": as_of,
        "iip_general_yoy_pct": iip_data.get("iip_general_yoy_pct"),
        "iip_mfg_yoy_pct": iip_data.get("iip_mfg_yoy_pct"),
        "iip_sectors": iip_data.get("iip_sectors", {}),
    })
    save_india_sector_quant(existing, yaml_path)
    return IndiaQuantSyncResult(
        macro_upserted=0,
        sector_buckets_updated=len(iip_data.get("iip_sectors", {})),
        as_of_date=as_of,
        yaml_path=yaml_path,
    )


def sync_rbi_sectoral_credit_to_db(
    session: Session,
    *,
    data_dir: Path,
    client: PoliteClient | None = None,
) -> IndiaQuantSyncResult:
    """Fetch RBI sectoral bank credit YoY, upsert headline rate, and merge YAML."""
    yaml_path = data_dir / INDIA_SECTOR_QUANT_FILENAME
    credit_data = fetch_rbi_sectoral_credit(client=client)
    if not credit_data:
        return IndiaQuantSyncResult(0, 0, "", yaml_path)

    as_of = str(credit_data.get("rbi_credit_as_of") or "")
    headline_yoy = credit_data.get("india_credit_growth_yoy_pct")
    upserted = 0
    if headline_yoy is not None and as_of:
        upserted = upsert_macro_rows(session, [{
            "series_id": "india_credit_growth_yoy_pct",
            "market": "IN",
            "obs_date": as_of,
            "published_at": as_of,
            "value": float(headline_yoy),
            "unit": "%",
            "source": "RBI:SECTORAL_CREDIT",
        }]).upserted_count
        session.commit()

    existing = load_india_sector_quant(yaml_path)
    existing.update({
        "updated_at": datetime.now(UTC).isoformat(),
        "rbi_credit_as_of": as_of,
        "rbi_bulletin_as_of": credit_data.get("rbi_bulletin_as_of", as_of),
        "india_credit_growth_yoy_pct": headline_yoy,
        "rbi_credit_sectors": credit_data.get("rbi_credit_sectors", {}),
    })
    save_india_sector_quant(existing, yaml_path)
    return IndiaQuantSyncResult(
        macro_upserted=upserted,
        sector_buckets_updated=len(credit_data.get("rbi_credit_sectors", {})),
        as_of_date=as_of,
        yaml_path=yaml_path,
    )


def sync_cga_capex_to_db(
    session: Session,
    *,
    data_dir: Path,
    client: PoliteClient | None = None,
    as_of_date: str | None = None,
) -> IndiaQuantSyncResult:
    """Fetch official CGA Union Capex YoY + ministry pace, upsert macro row & merge YAML."""
    yaml_path = data_dir / INDIA_SECTOR_QUANT_FILENAME
    cga_data = fetch_cga_union_capex(client=client, as_of_date=as_of_date)
    if not cga_data:
        return IndiaQuantSyncResult(0, 0, "", yaml_path)

    as_of = str(cga_data.get("cga_as_of") or "")
    macro_rows = list(cga_data.get("macro_rows") or ())
    upserted = 0
    if macro_rows:
        upserted = upsert_macro_rows(session, macro_rows).upserted_count
        session.commit()

    existing = load_india_sector_quant(yaml_path)
    existing.update({
        "updated_at": datetime.now(UTC).isoformat(),
        "cga_as_of": as_of,
        "cga_fy": cga_data.get("cga_fy"),
        "union_capex_ytd_yoy_pct": cga_data.get("union_capex_ytd_yoy_pct"),
        "union_capex_be_inr_cr": cga_data.get("union_capex_be_inr_cr"),
        "union_capex_actuals_inr_cr": cga_data.get("union_capex_actuals_inr_cr"),
        "union_capex_prior_ytd_inr_cr": cga_data.get("union_capex_prior_ytd_inr_cr"),
        "union_capex_pct_of_be": cga_data.get("union_capex_pct_of_be"),
        "union_capex_coppy_pct_of_be": cga_data.get("union_capex_coppy_pct_of_be"),
        "cga_capex_sectors": cga_data.get("cga_capex_sectors", {}),
    })
    save_india_sector_quant(existing, yaml_path)
    return IndiaQuantSyncResult(
        macro_upserted=upserted,
        sector_buckets_updated=len(cga_data.get("cga_capex_sectors", {})),
        as_of_date=as_of,
        yaml_path=yaml_path,
    )


def sync_dgtr_remedies_to_store(
    *,
    data_dir: Path,
    client: PoliteClient | None = None,
    max_cases: int = 12,
    as_of_date: str | None = None,
) -> IndiaQuantSyncResult:
    """Fetch official DGTR trade remedy cases, merge YAML claims & sector summary."""
    yaml_path = data_dir / INDIA_SECTOR_QUANT_FILENAME
    claims_path = data_dir / "policy_claims.yaml"
    dgtr = fetch_dgtr_trade_remedies(client=client, max_cases=max_cases, as_of_date=as_of_date)
    if not dgtr or not dgtr.get("cases"):
        return IndiaQuantSyncResult(0, 0, "", yaml_path)

    claims = dgtr.get("claims") or []
    merge_res = merge_and_save_policy_claims(claims, claims_path) if claims else None

    as_of = str(dgtr.get("dgtr_as_of") or "")
    existing = load_india_sector_quant(yaml_path)
    existing.update({
        "updated_at": datetime.now(UTC).isoformat(),
        "dgtr_as_of": as_of,
        "dgtr_cases_count": dgtr.get("dgtr_cases_count", 0),
        "dgtr_china_cases_count": dgtr.get("dgtr_china_cases_count", 0),
        "dgtr_sectors": dgtr.get("dgtr_sectors", {}),
    })
    save_india_sector_quant(existing, yaml_path)
    return IndiaQuantSyncResult(
        macro_upserted=(merge_res.added_count + merge_res.updated_count) if merge_res else 0,
        sector_buckets_updated=len(dgtr.get("dgtr_sectors", {})),
        as_of_date=as_of,
        yaml_path=yaml_path,
    )
