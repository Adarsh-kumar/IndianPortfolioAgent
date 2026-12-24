"""
Allocation policy: sleeves, targets by risk band, and the limits used to flag drift.

Everything an investor might want to tune lives here, as plain numbers.

Sleeves
    core     broad-index and factor funds/ETFs: the spine of the portfolio
    policy   direct stocks in sectors where policy execution is evidenced (stage 2+, rated BUY)
    option   direct stocks that are early-stage or contrarian bets, kept small on purpose
    ballast  debt, gold, liquid: what you do not want to fall with equities

Targets are shares of the WHOLE portfolio, including assets held outside the broker
statement (pass those in as external values, or ballast will look empty).
"""
from __future__ import annotations

from dataclasses import dataclass

SLEEVES: tuple[str, ...] = ("core", "policy", "option", "ballast")
UNASSIGNED = "unassigned"
RISK_BANDS: tuple[str, ...] = ("low", "medium", "high")

# Same label store/sector_map.py uses; duplicated here so this module stays free of
# heavy imports (tests/test_rebalance_api.py asserts the two agree).
UNMAPPED_SECTOR = "Unmapped"

TARGETS: dict[str, dict[str, float]] = {
    "low":    {"core": 60.0, "policy": 12.0, "option": 5.0,  "ballast": 23.0},
    "medium": {"core": 47.0, "policy": 23.0, "option": 10.0, "ballast": 20.0},
    "high":   {"core": 35.0, "policy": 35.0, "option": 15.0, "ballast": 15.0},
}

# Standard Growth PMS Strategy (PRD FR-1 / FR-2)
GROWTH_SLEEVES: tuple[str, ...] = (
    "core",
    "compounders",
    "policy_cyclical",
    "contra_early",
    "ballast",
)
TRACKING = "tracking"

GROWTH_TARGETS: dict[str, dict[str, float]] = {
    "low":    {"core": 55.0, "compounders": 15.0, "policy_cyclical": 7.0,  "contra_early": 3.0,  "ballast": 20.0},
    "medium": {"core": 45.0, "compounders": 25.0, "policy_cyclical": 15.0, "contra_early": 5.0,  "ballast": 10.0},
    "high":   {"core": 30.0, "compounders": 35.0, "policy_cyclical": 20.0, "contra_early": 10.0, "ballast": 5.0},
}

CONTRA_CEILING_PCT = 15.0
DEFAULT_MIN_ANALYSIS_INR = 50_000.0
TARGET_MAX_ACTIVE_HOLDINGS = 30
TAIL_POSITION_PCT = 1.5
LOSER_TRIAGE_PNL_PCT = -25.0
FACTOR_CLUSTER_LIMIT_PCT = 30.0

# Largest weight (% of portfolio) any one direct stock may reach.
SINGLE_STOCK_CAP_PCT = 8.0
# Option / contra-early sleeve stocks are sized as small bets.
OPTION_POSITION_CAP_PCT = 2.0
# No sector above this share of direct-stock value.
SECTOR_LIMIT_PCT = 20.0
# When a stock is over its cap, trim at most this fraction of the position per review,
# so a winner is cut back rather than sold out.
MAX_TRIM_FRACTION = 1 / 3

# 5/25 rule: sleeves with a target of at least this many % use an absolute band,
# smaller ones a relative band.
LARGE_SLEEVE_PCT = 20.0
ABSOLUTE_BAND_PP = 5.0
RELATIVE_BAND = 0.25


@dataclass(frozen=True)
class StrategyProfile:
    """Tunable strategy parameters for growth-portfolio alignment."""

    risk_band: str = "medium"
    min_analysis_inr: float = DEFAULT_MIN_ANALYSIS_INR
    contra_ceiling_pct: float = CONTRA_CEILING_PCT
    target_max_active_holdings: int = TARGET_MAX_ACTIVE_HOLDINGS
    tail_position_pct: float = TAIL_POSITION_PCT
    loser_triage_pnl_pct: float = LOSER_TRIAGE_PNL_PCT
    factor_cluster_limit_pct: float = FACTOR_CLUSTER_LIMIT_PCT
