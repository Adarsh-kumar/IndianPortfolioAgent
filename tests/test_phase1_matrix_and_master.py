from __future__ import annotations

from indian_portfolio_agent.analysis.macro_regime import (
    GlobalMacroSnapshot,
    IndicatorPoint,
    assess_macro_regime,
)
from indian_portfolio_agent.analysis.sector_matrix import derive_sector_views
from indian_portfolio_agent.portfolio.security_master_builder import (
    build_security_master_from_nifty500,
    enrich_security_master_csv,
    write_security_master_csv,
)
from indian_portfolio_agent.portfolio.sleeves import SectorView
from indian_portfolio_agent.store.sector_map import all_canonical_sectors


def test_derive_sector_views_covers_all_35_canonical_sectors_and_transmits_macro():
    # Stress macro: tight US rates, risk-off HY spread, slowing credit, high Brent, China PPI deflation
    stress_snap = GlobalMacroSnapshot(
        as_of_date="2026-12-20",
        us_10y_yield_pct=IndicatorPoint(4.8),
        in_10y_yield_pct=IndicatorPoint(6.5),  # spread 170 bps < 200 -> TIGHT_NARROW_CARRY
        us_hy_oas_bps=IndicatorPoint(500.0),    # > 450 -> RISK_OFF
        india_credit_growth_yoy_pct=IndicatorPoint(9.5),  # < 10.5 -> SLOWING
        india_mfg_pmi=IndicatorPoint(49.5),
        brent_crude_usd=IndicatorPoint(75.0),   # neutral oil so China deflation dominates
        china_ppi_yoy_pct=IndicatorPoint(-2.5), # <= -1.0 -> DUMPING_HEADWIND
    )
    stress_assess = assess_macro_regime(stress_snap)
    assert stress_assess.rates_carry_regime == "TIGHT_NARROW_CARRY"
    assert stress_assess.liquidity_flow_regime == "RISK_OFF"
    assert stress_assess.domestic_growth_credit == "SLOWING"
    assert stress_assess.china_supply_commodity == "DUMPING_HEADWIND"

    canonical = all_canonical_sectors()
    views = derive_sector_views(stress_snap, stress_assess, sectors=canonical)
    assert set(views.keys()) == set(canonical)
    assert len(views) == 35

    # Steel & Metals: china_dumping=-1.0 * -1.5 = -1.5 -> trade=-2; reg=0; mon=0; govt_capex=0.7 * -1.0 -> fiscal=-1
    # net_macro = 25*(-2/2) + 30*0 + 20*0 + 25*(-1/2) = -25 - 12.5 = -37.5 <= -25 -> HEADWIND (multiplier 0.5, cap 4.5*0.5=2.25)
    steel = views["Steel & Metals"]
    assert steel.axis_regime == "HEADWIND"
    assert steel.net_macro_score == -37.5
    assert steel.rating == "CAUTIOUS"
    assert steel.max_position_pct == 2.25

    # Bullish / Easing macro: spread 260bps (>=200), low CPI 3.8 -> EASING; credit 14.8% & capex 16% -> ACCELERATING
    bull_snap = GlobalMacroSnapshot(
        as_of_date="2026-12-20",
        us_10y_yield_pct=IndicatorPoint(3.8),
        in_10y_yield_pct=IndicatorPoint(6.4),
        india_cpi_yoy_pct=IndicatorPoint(3.8),
        india_credit_growth_yoy_pct=IndicatorPoint(14.8),
        union_capex_ytd_yoy_pct=IndicatorPoint(16.0),
        brent_crude_usd=IndicatorPoint(70.0),
        china_ppi_yoy_pct=IndicatorPoint(0.5),
    )
    bull_assess = assess_macro_regime(bull_snap)
    bull_views = derive_sector_views(bull_snap, bull_assess, sectors=canonical)

    # Infrastructure: trade=0, reg=1, mon=1 (rate_sig=1.5*0.6 + 0=0.9->1), fiscal=2 (1.0*1.5=1.5->2)
    # net_macro = 25*0 + 30*(1/2) + 20*(1/2) + 25*(2/2) = 0 + 15 + 10 + 25 = 50.0 >= 25 -> TAILWIND, STRONG_BUY
    infra = bull_views["Infrastructure"]
    assert infra.axis_regime == "TAILWIND"
    assert infra.net_macro_score == 50.0
    assert infra.rating == "STRONG_BUY"
    assert infra.max_position_pct == 6.0

    # Explicit overrides take precedence
    custom = SectorView("Infrastructure", 2, "HOLD", "HIGH", 2.0, run_id="custom")
    overridden = derive_sector_views(bull_snap, bull_assess, sectors=canonical, overrides={"Infrastructure": custom})
    assert overridden["Infrastructure"] is custom


def test_build_security_master_from_nifty500_preserves_overrides_and_maps_archetypes(tmp_path):
    sample_csv = (
        "Company Name,Industry,Symbol,Series,ISIN Code,Basic Industry\n"
        "HDFC Bank Ltd.,Financial Services,HDFCBANK,EQ,INE040A01034,Private Sector Bank\n"
        "BSE Ltd.,Financial Services,BSE,EQ,INE118H01025,Exchange and Data Platform\n"
        "SBI Life Insurance Co. Ltd.,Financial Services,SBILIFE,EQ,INE123W01016,Life Insurance\n"
        "Infosys Ltd.,Information Technology,INFY,EQ,INE009A01021,Computers - Software & Consulting\n"
        "Bharat Electronics Ltd.,Capital Goods,BEL,EQ,INE263A01024,Aerospace & Defense\n"
        "KPI Green Energy Ltd.,Power,KPIGREEN,EQ,INE542W01025,Power Generation\n"
        "Apollo Hospitals Enterprise Ltd.,Healthcare,APOLLOHOSP,EQ,INE437A01024,Hospital\n"
        "Syngene International Ltd.,Healthcare,SYNGENE,EQ,INE398R01022,Pharmaceuticals\n"
    ).encode("utf-8")

    existing = {
        "INE542W01025": {"canonical_sector": "Energy & Power", "archetype": "infra_epc_psu"},
    }
    res = build_security_master_from_nifty500(sample_csv, existing_master=existing, preserve_existing=True)
    assert res.total_rows == 8
    assert res.mapped_count == 8
    assert res.unmapped_count == 0
    assert res.preserved_overrides == 1

    by_isin = {r["isin"]: r for r in res.rows}
    assert by_isin["INE040A01034"]["canonical_sector"] == "Banking & Finance"
    assert by_isin["INE040A01034"]["archetype"] == "financial_nbcf_markets"

    assert by_isin["INE118H01025"]["canonical_sector"] == "Capital Markets"
    assert by_isin["INE118H01025"]["archetype"] == "financial_nbcf_markets"

    assert by_isin["INE123W01016"]["canonical_sector"] == "Insurance"
    assert by_isin["INE123W01016"]["archetype"] == "financial_nbcf_markets"

    assert by_isin["INE009A01021"]["canonical_sector"] == "Digital & IT Services"
    assert by_isin["INE009A01021"]["archetype"] == "consumer_platform"

    assert by_isin["INE263A01024"]["canonical_sector"] == "Defence"
    assert by_isin["INE263A01024"]["archetype"] == "infra_epc_psu"

    assert by_isin["INE437A01024"]["canonical_sector"] == "Healthcare"
    assert by_isin["INE437A01024"]["archetype"] == "consumer_platform"

    assert by_isin["INE398R01022"]["canonical_sector"] == "Pharmaceuticals"
    assert by_isin["INE398R01022"]["archetype"] == "complex_mfg_pharma"
    assert by_isin["INE398R01022"]["sub_sector"] == "cdmo_api_pharma"
    assert by_isin["INE398R01022"]["value_chain_role"] == "exporter"
    assert by_isin["INE118H01025"]["sub_sector"] == "exchanges_wealth_amc"
    assert by_isin["INE263A01024"]["sub_sector"] == "defence_aerospace"

    dest = write_security_master_csv(res.rows, tmp_path / "security_master.csv")
    assert dest.is_file()

    # load_security_master preserves sub_sector and value_chain_role
    from indian_portfolio_agent.portfolio.sectors import load_security_master
    loaded = load_security_master(dest)
    assert loaded["INE398R01022"]["sub_sector"] == "cdmo_api_pharma"
    assert loaded["INE398R01022"]["value_chain_role"] == "exporter"

    # enrich_security_master_csv fills missing sub_sector/value_chain_role cleanly
    res2 = enrich_security_master_csv(dest)
    assert res2.preserved_overrides == 8
