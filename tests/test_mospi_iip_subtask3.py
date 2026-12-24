from __future__ import annotations

import json

from indian_portfolio_agent.acquire.sources.mospi_iip import (
    fetch_mospi_iip_sectors,
    parse_mospi_iip_records,
)
from indian_portfolio_agent.retrieve.india_quant_sync import (
    load_india_sector_quant,
    save_india_sector_quant,
    sync_mospi_iip_to_yaml,
)


def _rec(year: int, month: str, rtype: str, cat: str, sub: str, idx: float, yoy: float) -> dict:
    return {
        "base_year": "2022-23",
        "year": year,
        "month": month,
        "type": rtype,
        "category": cat,
        "sub_category": sub,
        "index": str(idx),
        "growth_rate": str(yoy),
    }


def test_parse_mospi_iip_records_computes_momentum_and_regimes():
    months = ["May", "June", "July", "August", "September", "October"]
    # Electrical equipment accelerating: 10, 12, 14, 20, 25, 30.8 -> 6M=18.63, 3M=25.27 -> +6.64pp
    elec_yoy = [10.0, 12.0, 14.0, 20.0, 25.0, 30.8]
    # Chemicals contracting in latest month
    chem_yoy = [2.0, 1.5, 1.0, 0.5, -0.5, -1.8]

    records = []
    for m, ey, cy in zip(months, elec_yoy, chem_yoy):
        records.append(_rec(2026, m, "General", "General", "", 126.0, 8.5))
        records.append(_rec(2026, m, "Sectoral", "Manufacturing", "", 124.0, 9.0))
        records.append(_rec(2026, m, "Sectoral", "Manufacturing", "Manufacture of Electrical Equipment", 160.0, ey))
        records.append(_rec(2026, m, "Sectoral", "Manufacturing", "Manufacture of Chemicals and Chemical Products", 108.0, cy))
        records.append(_rec(2026, m, "Use-based category", "Capital Goods", "", 143.1, 22.5))

    parsed = parse_mospi_iip_records(records)
    assert parsed["iip_as_of"] == "2026-10-31"
    assert parsed["iip_general_yoy_pct"] == 8.5
    assert parsed["iip_mfg_yoy_pct"] == 9.0

    elec = parsed["iip_sectors"]["Manufacture of Electrical Equipment"]
    assert elec["latest_yoy_pct"] == 30.8
    assert elec["regime"] == "ACCELERATING"
    assert elec["momentum_delta_pp"] > 6.0
    assert "capital_goods_grid_power" in elec["sub_sectors"]

    chem = parsed["iip_sectors"]["Manufacture of Chemicals and Chemical Products"]
    assert chem["latest_yoy_pct"] == -1.8
    assert chem["regime"] == "CONTRACTING"
    assert "specialty_chemicals" in chem["sub_sectors"]


def test_sync_mospi_iip_paginates_and_preserves_existing_fpi_yaml(tmp_path):
    save_india_sector_quant({"fpi_as_of": "2026-12-15", "fpi_sectors": {"Chemicals": {"net_90d_inr_cr": -2310.0}}}, tmp_path / "india_sector_quant.yaml")

    class _FakeClient:
        def get_text(self, url: str) -> str:
            if "year=2025" in url:
                return json.dumps({"data": [], "meta_data": {"totalPages": 1}})
            if "year=2026" in url and "page=1" in url:
                return json.dumps({
                    "data": [_rec(2026, "September", "Sectoral", "Manufacturing", "Manufacture of Basic Metals", 130.0, 3.2)],
                    "meta_data": {"totalPages": 2},
                })
            if "year=2026" in url and "page=2" in url:
                return json.dumps({
                    "data": [_rec(2026, "October", "Sectoral", "Manufacturing", "Manufacture of Basic Metals", 135.0, 4.4)],
                    "meta_data": {"totalPages": 2},
                })
            raise AssertionError(f"unexpected url: {url}")

    # Direct fetch verification across 2 pages
    fetched = fetch_mospi_iip_sectors(client=_FakeClient(), ref_year=2026)
    assert fetched["iip_sectors"]["Manufacture of Basic Metals"]["months_observed"] == 2
    assert fetched["iip_sectors"]["Manufacture of Basic Metals"]["latest_yoy_pct"] == 4.4

    res = sync_mospi_iip_to_yaml(data_dir=tmp_path, client=_FakeClient(), ref_year=2026)
    assert res.as_of_date == "2026-10-31"
    assert res.sector_buckets_updated == 1

    yml = load_india_sector_quant(tmp_path / "india_sector_quant.yaml")
    assert yml["fpi_sectors"]["Chemicals"]["net_90d_inr_cr"] == -2310.0
    assert yml["iip_sectors"]["Manufacture of Basic Metals"]["latest_yoy_pct"] == 4.4
