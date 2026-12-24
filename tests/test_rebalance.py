from datetime import UTC, datetime

import pytest

from indian_portfolio_agent.api.schemas import SnapshotOut
from indian_portfolio_agent.portfolio.rebalance import PositionIn, build_rebalance
from indian_portfolio_agent.portfolio.sleeves import SectorView

SNAP = SnapshotOut(id=1, as_of_date=None, uploaded_at=datetime(2026, 12, 1, tzinfo=UTC), holdings_count=3)
VIEWS = {"Defence": SectorView("Defence", 3, "BUY", "HIGH", 4.0)}


def pos(isin, name, sector, sleeve, value, buy=None, source="derived"):
    return PositionIn(isin, name, sector, sleeve, source, value, buy if buy is not None else value)


def scenario():
    return [
        pos("INE000A00001", "ALPHA DEFENCE LTD", "Defence", "policy", 30_000, 20_000),
        pos("INE000A00002", "BETA PHARMA LTD", "Pharmaceuticals", "option", 10_000, 12_000),
        pos("INE000A00003", "NIFTY 50 ETF", "Unmapped", "core", 40_000),
    ]


def run(positions=None, band="medium", external=None, views=VIEWS):
    ext = {"ballast": 20_000} if external is None else external
    return build_rebalance(SNAP, positions or scenario(), band, ext, views)


def row(out, sleeve):
    return next(r for r in out.sleeves if r.sleeve == sleeve)


def test_sleeve_drift_against_medium_targets():
    out = run()
    assert out.total_value == 100_000
    core, policy, option, ballast = (row(out, s) for s in ("core", "policy", "option", "ballast"))
    # core 40 vs 47: 7pp under, past the 5pp band; add 7% of 100,000
    assert (core.actual_pct, core.drift_pp, core.breached, core.action) == (40.0, -7.0, True, "add")
    assert core.gap_value == 7_000
    # policy 30 vs 23: 7pp over
    assert (policy.actual_pct, policy.breached, policy.action) == (30.0, True, "trim")
    assert policy.gap_value == -7_000
    # option 10 vs 10, ballast 20 vs 20: on target
    assert (option.breached, option.action) == (False, "hold")
    assert (ballast.breached, ballast.action) == (False, "hold")


def test_position_caps_and_trim_size():
    out = run()
    a, b = out.position_flags  # sorted by excess, largest first
    # ALPHA: 30% against min(8, stage-3 cap 4) = 4 -> 26% = 26,000 over;
    # trim is capped at one third of the 30,000 position
    assert (a.isin, a.weight_pct, a.cap_pct, a.excess_value, a.suggested_trim_value) == (
        "INE000A00001", 30.0, 4.0, 26_000, 10_000)
    assert a.unrealised_pnl_pct == 50.0
    # BETA: option sleeve cap 2% -> 8,000 over; a third of 10,000 is 3,333.33
    assert (b.isin, b.excess_value, b.suggested_trim_value) == ("INE000A00002", 8_000, 3_333.33)
    assert b.unrealised_pnl_pct == pytest.approx(-16.67)
    # the ETF is a fund and is never flagged as a single-stock overweight
    assert all(f.sleeve != "core" for f in out.position_flags)


def test_trim_is_the_excess_when_that_is_smaller_than_a_third():
    out = run([pos("INE000A00001", "ALPHA DEFENCE LTD", "Defence", "policy", 10_000, 10_000),
               pos("INE000A00003", "NIFTY 50 ETF", "Unmapped", "core", 90_000)], external={})
    (flag,) = out.position_flags  # 10% vs cap 4%: 6,000 over; a third of 10,000 is 3,333.33
    assert flag.excess_value == 6_000 and flag.suggested_trim_value == 3_333.33
    out = run([pos("INE000A00001", "ALPHA DEFENCE LTD", "Defence", "policy", 5_000, 5_000),
               pos("INE000A00003", "NIFTY 50 ETF", "Unmapped", "core", 95_000)], external={})
    (flag,) = out.position_flags  # 5% vs cap 4%: only 1,000 over
    assert flag.excess_value == 1_000 and flag.suggested_trim_value == 1_000


def test_concentration_is_over_direct_stocks_only():
    c = run().concentration
    # shares .75 / .25 -> HHI .625 -> 1.6 effective positions, in two sectors
    assert c.holdings_count == 2
    assert c.effective_holdings == 1.6 and c.effective_sectors == 1.6
    assert c.top3_share_pct == 100.0 and c.unmapped_pct == 0.0
    assert [(s.sector, s.share_pct, s.over_limit) for s in c.sector_shares] == [
        ("Defence", 75.0, True), ("Pharmaceuticals", 25.0, True)]


def test_missing_external_ballast_shows_as_an_underweight():
    out = run(external={})  # no ballast declared: total is 80,000
    ballast = row(out, "ballast")
    assert ballast.actual_pct == 0.0 and ballast.breached and ballast.action == "add"


def test_unassigned_holdings_are_reported_not_hidden():
    positions = scenario() + [pos("INE000A00004", "GAMMA LTD", "Banking", "unassigned", 20_000)]
    out = run(positions)
    un = row(out, "unassigned")
    assert un.action == "classify" and un.target_pct is None and un.value == 20_000
    assert any("not in a sleeve" in a for a in out.actions)


def test_a_stock_with_no_view_gets_the_default_single_stock_cap():
    positions = [pos("INE000A00004", "GAMMA LTD", "Banking", "unassigned", 12_000),
                 pos("INE000A00003", "NIFTY 50 ETF", "Unmapped", "core", 88_000)]
    (flag,) = run(positions, external={}).position_flags
    assert flag.cap_pct == 8.0 and flag.weight_pct == 12.0 and flag.excess_value == 4_000


def test_manual_flag_is_carried_through():
    positions = scenario()
    positions[0] = pos("INE000A00001", "ALPHA DEFENCE LTD", "Defence", "policy", 30_000, 20_000, "manual")
    assert next(p for p in run(positions).positions if p.isin == "INE000A00001").sleeve_source == "manual"


def test_actions_are_ordered_and_readable():
    actions = run().actions
    assert any(a.startswith("core:") and "Add about ₹7,000" in a for a in actions)
    assert any(a.startswith("policy:") and "trim" in a for a in actions)
    assert any(a.startswith("ALPHA DEFENCE LTD") for a in actions)


def test_a_portfolio_without_staged_sectors_says_so():
    out = run(views={})
    assert any("staged analysis" in n for n in out.notes)


@pytest.mark.parametrize("kwargs,match", [
    ({"band": "extreme"}, "risk band"),
    ({"external": {"gold": 5}}, "Unknown sleeve"),
    ({"external": {"ballast": -1}}, "negative"),
])
def test_bad_input_is_rejected(kwargs, match):
    with pytest.raises(ValueError, match=match):
        build_rebalance(SNAP, scenario(), kwargs.get("band", "medium"),
                        kwargs.get("external", {}), VIEWS)


def test_empty_portfolio_is_rejected():
    with pytest.raises(ValueError):
        build_rebalance(SNAP, [], "medium", {}, VIEWS)
