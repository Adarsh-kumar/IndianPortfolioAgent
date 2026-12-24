import pytest

from indian_portfolio_agent.portfolio.allocation import (
    GROWTH_SLEEVES,
    GROWTH_TARGETS,
    StrategyProfile,
)
from indian_portfolio_agent.portfolio.growth_alignment import (
    CompanyView,
    GrowthHoldingIn,
    WatchlistCandidate,
    classify_growth_sleeve,
    evaluate_growth_portfolio,
)
from indian_portfolio_agent.portfolio.sleeves import SectorView, default_sleeve


def test_growth_targets_sum_to_100():
    for band, targets in GROWTH_TARGETS.items():
        assert set(targets) == set(GROWTH_SLEEVES), band
        assert sum(targets.values()) == pytest.approx(100.0), band


def test_inf_isin_etfs_are_recognized_as_core():
    assert default_sleeve("MIRAEAMC - MAHKTECH", "Unmapped", {}, isin="INF769K01HS7") == "core"
    assert default_sleeve("MIRAEAMC - MAFANG", "Unmapped", {}, isin="INF769K01HF4") == "core"


def test_tracking_filter_uses_max_of_buy_and_current_value():
    prof = StrategyProfile(min_analysis_inr=50_000)
    # Dust tracking position (<50k on both) -> tracking
    s1, _ = classify_growth_sleeve(
        GrowthHoldingIn("INE000000001", "TINY TRACKER", "Defence", 24_000, 36_000),
        {}, {}, prof,
    )
    assert s1 == "tracking"
    # Meaningful loser (1.2L invested, now 32k) stays active, NOT tracking
    s2, _ = classify_growth_sleeve(
        GrowthHoldingIn("INE000000002", "LOSER CO", "Services (General)", 32_000, 120_000),
        {"Services (General)": SectorView("Services (General)", 4, "BUY", "HIGH", 6.0)},
        {}, prof,
    )
    assert s2 == "policy_cyclical"


def test_growth_alignment_end_to_end():
    views = {
        "Pharmaceuticals": SectorView("Pharmaceuticals", 4, "BUY", "HIGH", 6.0, axis_regime="TAILWIND", net_macro_score=52.5),
        "Manufacturing": SectorView("Manufacturing", 4, "BUY", "HIGH", 6.0, axis_regime="HEADWIND", net_macro_score=-30.0),
        "Media & Entertainment": SectorView("Media & Entertainment", 4, "HOLD", "MEDIUM", 2.25, axis_regime="BALANCED", net_macro_score=10.0),
    }
    comp_views = {
        # Stage 4 GARP Compounder
        "INE794A01010": CompanyView("INE794A01010", 4, 88.3, 2, 6.0, (), ("us_export", "china_supply")),
        # Value trap loser
        "INE338H01029": CompanyView("INE338H01029", 2, 46.7, 1, 2.12, ("value_trap_risk", "qual_without_cash"), ("china_supply",)),
        # Contra / headwind loser
        "INE000A00099": CompanyView("INE000A00099", 2, 50.0, 1, 2.12, ("qual_without_cash",), ("china_supply",)),
    }
    holdings = [
        GrowthHoldingIn("INE794A01010", "NEULAND LABS", "Pharmaceuticals", 40_000, 30_000),      # buy < 50k -> Wait! make >=50k so active
        GrowthHoldingIn("INE338H01029", "CONCORD BIOTECH", "Pharmaceuticals", 220_000, 320_000), # -31.25% loss + value_trap_risk
        GrowthHoldingIn("INE000A00099", "CHEM LOSER LTD", "Manufacturing", 120_000, 200_000),    # -40% loss + HEADWIND + qual_without_cash
        GrowthHoldingIn("INF769K01HS7", "MIRAEAMC - MAHKTECH", "Unmapped", 130_000, 200_000),    # INF* ETF -> core
        GrowthHoldingIn("INE191H01014", "PVR INOX", "Media & Entertainment", 250_000, 180_000),  # HOLD -> contra_early (25% > 15% ceiling, >2% cap)
        GrowthHoldingIn("INE814H01029", "ADANI POWER TRACK", "Energy & Power", 200, 198),        # <50k -> tracking
    ]
    # Make NEULAND active (>=50k) and add a compounder below cap for deployment check
    holdings[0] = GrowthHoldingIn("INE794A01010", "NEULAND LABS", "Pharmaceuticals", 100_000, 75_000)

    watchlist = [
        WatchlistCandidate("INE949L01017", "LAURUS LABS", "Pharmaceuticals", "compounders"),
        WatchlistCandidate("INE000BAD001", "TRAP WATCH", "Pharmaceuticals", "compounders"),
    ]
    comp_views["INE949L01017"] = CompanyView("INE949L01017", 4, 85.0, 2, 6.0)
    comp_views["INE000BAD001"] = CompanyView("INE000BAD001", 2, 42.0, 1, 2.12, ("value_trap_risk",))

    out = evaluate_growth_portfolio(
        holdings,
        views,
        comp_views,
        external={"ballast": 180_000},
        watchlist=watchlist,
        profile=StrategyProfile(risk_band="medium", target_max_active_holdings=3),
    )
    # Total = 100k + 220k + 120k + 130k + 250k + 200 + 180k = 1,000,200
    assert out.total_value == pytest.approx(1_000_200.0)
    assert out.tracking_holdings == ["ADANI POWER TRACK"]
    # Active direct: Neuland (compounders), Concord (contra_early), Chem Loser (policy_cyclical), PVR (contra_early) -> 4 > 3
    assert out.active_direct_count == 4
    assert out.sprawl_over_limit is True
    # contra_early = 220k + 250k = 470k (~46.99% > 15% ceiling); policy_cyclical = 120k (~12.00%)
    contra = next(s for s in out.sleeves if s.sleeve == "contra_early")
    policy_cyc = next(s for s in out.sleeves if s.sleeve == "policy_cyclical")
    assert contra.actual_pct == pytest.approx(470_000 / 1_000_200 * 100, abs=0.05)
    assert policy_cyc.actual_pct == pytest.approx(120_000 / 1_000_200 * 100, abs=0.05)
    assert out.contra_ceiling_breached is True
    # Loser triage picks up Concord (-31.25%) and Chem Loser (-40%)
    loser_names = {x.name for x in out.loser_triage}
    assert loser_names == {"CONCORD BIOTECH", "CHEM LOSER LTD"}
    # Factor cluster china_supply = (100k + 220k + 120k) / 690k = 63.77% > 30%
    china_cluster = next(c for c in out.factor_clusters if c.cluster == "china_supply")
    assert china_cluster.over_limit is True
    # Watchlist deployment excludes TRAP WATCH (value_trap_risk) and includes LAURUS LABS
    dep_names = [d.name for d in out.deployment_ideas]
    assert "LAURUS LABS" in dep_names and "TRAP WATCH" not in dep_names
    assert "NEULAND LABS" not in dep_names  # 10% weight >= 6% cap, no headroom


def test_policy_cyclical_routing_splits_stage_and_flags():
    views = {
        "Defence": SectorView("Defence", 3, "STRONG_BUY", "LOW", 4.0, axis_regime="TAILWIND", net_macro_score=25.0),
        "Media & Entertainment": SectorView("Media & Entertainment", 2, "HOLD", "MEDIUM", 2.0),
    }
    comp_views = {
        "INE263A01024": CompanyView("INE263A01024", 3, 72.0, 2, 4.0, (), ("govt_capex",)),
        "INE0DD101019": CompanyView("INE0DD101019", 2, 65.0, 2, 2.5, (), ("govt_capex",)),
        "INE095N01031": CompanyView("INE095N01031", 3, 70.0, 2, 4.0, ("qual_without_cash",), ("govt_capex",)),
        "INE338H01029": CompanyView("INE338H01029", 2, 45.0, 1, 2.1, ("value_trap_risk",)),
        "INE191H01014": CompanyView("INE191H01014", 3, 74.0, 2, 2.25),
    }
    p = StrategyProfile()
    assert classify_growth_sleeve(GrowthHoldingIn("INE263A01024", "BEL", "Defence", 100_000, 80_000), views, comp_views, p) == ("compounders", "derived")
    assert classify_growth_sleeve(GrowthHoldingIn("INE0DD101019", "RAILTEL", "Defence", 100_000, 80_000), views, comp_views, p) == ("policy_cyclical", "derived")
    assert classify_growth_sleeve(GrowthHoldingIn("INE095N01031", "NBCC", "Defence", 100_000, 80_000), views, comp_views, p) == ("policy_cyclical", "derived")
    assert classify_growth_sleeve(GrowthHoldingIn("INE338H01029", "CONCORD", "Defence", 100_000, 80_000), views, comp_views, p) == ("contra_early", "derived")
    assert classify_growth_sleeve(GrowthHoldingIn("INE191H01014", "PVR", "Media & Entertainment", 100_000, 80_000), views, comp_views, p) == ("contra_early", "derived")
