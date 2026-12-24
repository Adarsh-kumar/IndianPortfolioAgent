from indian_portfolio_agent.analysis.macro_regime import (
    IndicatorPoint,
    assess_macro_regime,
    format_macro_brief_for_prompt,
    snapshot_from_dict,
)


def test_easing_risk_on_accelerating_benign_regime():
    snap = snapshot_from_dict({
        "as_of_date": "2026-12-10",
        "us_10y_yield_pct": {"value": 3.8, "provenance": "indexed"},
        "in_10y_yield_pct": {"value": 6.6, "provenance": "indexed"},
        "india_cpi_yoy_pct": {"value": 4.2, "provenance": "indexed"},
        "us_hy_oas_bps": {"value": 310, "provenance": "indexed"},
        "net_fpi_equity_90d_inr_cr": {"value": 18_500, "provenance": "web"},
        "india_credit_growth_yoy_pct": {"value": 15.2, "provenance": "indexed"},
        "brent_crude_usd": {"value": 72.0, "provenance": "indexed"},
        "china_ppi_yoy_pct": {"value": 0.4, "provenance": "web"},
    })
    res = assess_macro_regime(snap)
    # (6.6 - 3.8) * 100 = 280.0 bps (>= 250 bps, CPI <= 4.5%, US10Y < 4.5%)
    assert res.in_us_10y_spread_bps == 280.0
    assert res.rates_carry_regime == "EASING"
    assert res.liquidity_flow_regime == "RISK_ON"
    assert res.domestic_growth_credit == "ACCELERATING"
    assert res.china_supply_commodity == "BENIGN"
    assert res.alerts == ()
    assert res.provenance_counts == {"indexed": 6, "web": 2}


def test_tight_carry_risk_off_and_china_dumping_alerts():
    snap = snapshot_from_dict({
        "as_of_date": "2026-12-10",
        "us_10y_yield_pct": 4.7,
        "in_10y_yield_pct": 6.5,  # 180 bps < 200 bps narrow carry
        "india_cpi_yoy_pct": 5.5,
        "us_hy_oas_bps": 480,
        "net_fpi_equity_90d_inr_cr": -45_000,
        "usd_inr_yoy_pct": 4.2,
        "india_credit_growth_yoy_pct": 9.8,
        "brent_crude_usd": 76.0,
        "china_ppi_yoy_pct": -2.4,
        "us_policy_notes": ["Tariffs raised on select imports"],
        "china_policy_notes": ["Chemical overcapacity continues"],
    })
    res = assess_macro_regime(snap)
    assert res.in_us_10y_spread_bps == 180.0
    assert res.rates_carry_regime == "TIGHT_NARROW_CARRY"
    assert res.liquidity_flow_regime == "RISK_OFF"
    assert res.domestic_growth_credit == "SLOWING"
    assert res.china_supply_commodity == "DUMPING_HEADWIND"
    assert any("180 bps" in a for a in res.alerts)
    assert any("China PPI" in a for a in res.alerts)

    brief = format_macro_brief_for_prompt(snap, res)
    assert "GLOBAL MACRO BRIEF" in brief
    assert "TIGHT_NARROW_CARRY" in brief
    assert "Tariffs raised" in brief


def test_brent_inflation_beats_dumping_and_malformed_inputs_safe():
    snap = snapshot_from_dict({
        "as_of_date": "2026-12-10",
        "brent_crude_usd": {"value": 91.5, "provenance": "web"},
        "china_ppi_yoy_pct": {"value": -1.5, "provenance": "web"},
        "us_10y_yield_pct": {"value": True},  # bool ignored
        "in_10y_yield_pct": "bad",
    })
    res = assess_macro_regime(snap)
    assert res.china_supply_commodity == "INPUT_INFLATION"
    assert any("Brent crude" in a for a in res.alerts)
    assert any("China PPI" in a for a in res.alerts)
    assert res.in_us_10y_spread_bps is None
    assert isinstance(snap.brent_crude_usd, IndicatorPoint)


def test_policy_corridor_dxy_usdcny_and_china_brent_separation():
    from indian_portfolio_agent.analysis.sector_matrix import _macro_signals

    snap = snapshot_from_dict({
        "as_of_date": "2026-12-21",
        "us_10y_yield_pct": 4.98,
        "in_10y_yield_pct": 7.23,
        "fed_funds_rate_pct": 5.0,
        "rbi_repo_rate_pct": 6.0,   # corridor 100 bps < 125 bps -> narrow policy carry
        "india_cpi_yoy_pct": 6.2,   # negative real repo (-0.2%)
        "dxy_index": 106.5,         # >= 106 suppresses RISK_ON
        "net_fpi_equity_90d_inr_cr": 20_000,
        "us_hy_oas_bps": 320,
        "union_capex_ytd_yoy_pct": 14.1,
        "brent_crude_usd": 87.8,    # INPUT_INFLATION
        "china_ppi_yoy_pct": 5.3,   # Reflating China PPI (+0.75) not masked by Brent!
        "usd_cny": 6.68,
    })
    res = assess_macro_regime(snap)
    assert res.rates_carry_regime == "TIGHT_NARROW_CARRY"
    assert res.liquidity_flow_regime == "NEUTRAL"  # DXY 106.5 blocks RISK_ON
    assert res.china_supply_commodity == "INPUT_INFLATION"
    assert any("RBI-Fed policy corridor" in a for a in res.alerts)
    assert any("DXY 106.5" in a for a in res.alerts)

    sig = _macro_signals(snap, res)
    assert sig["brent_sig"] == -1.5
    assert sig["china_sig"] == 0.75  # not zeroed out by Brent!

    brief = format_macro_brief_for_prompt(snap, res)
    assert "US Dollar Index (DXY): 106.5" in brief
    assert "Union Capex YTD YoY: 14.1%" in brief
    assert "Fed Funds Rate: 5%" in brief
