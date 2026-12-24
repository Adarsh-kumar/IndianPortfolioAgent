"""
Portfolio risk arithmetic. Plain Python, no dependencies, no I/O.

``risk_contributions`` needs a covariance matrix, which needs price history. Nothing
in the app stores prices yet, so the rebalance view does not call it; it is here,
tested, for when that data exists.
"""
from __future__ import annotations

from collections.abc import Sequence

from indian_portfolio_agent.portfolio.allocation import (
    ABSOLUTE_BAND_PP,
    LARGE_SLEEVE_PCT,
    RELATIVE_BAND,
)


def _normalised(values: Sequence[float]) -> list[float]:
    positive = [v for v in values if v > 0]
    total = sum(positive)
    return [v / total for v in positive] if total > 0 else []


def hhi(values: Sequence[float]) -> float:
    """Herfindahl-Hirschman index of the shares: 1/n if equal, 1 if a single holding."""
    return sum(w * w for w in _normalised(values))


def effective_number(values: Sequence[float]) -> float:
    """1/HHI: how many equal-sized positions would be as concentrated as this one."""
    h = hhi(values)
    return 1.0 / h if h > 0 else 0.0


def top_n_share(values: Sequence[float], n: int) -> float:
    """Fraction (0-1) of the total held in the n largest positions."""
    shares = sorted(_normalised(values), reverse=True)
    return sum(shares[:n])


def risk_contributions(weights: Sequence[float], cov: Sequence[Sequence[float]]) -> list[float]:
    """Each holding's share of portfolio variance (fractions summing to 1).

    ``weights`` are fractions of the portfolio; ``cov`` is the covariance matrix of
    returns in the same order. A holding can be 8% of capital and 20% of risk.
    """
    n = len(weights)
    if n == 0 or len(cov) != n or any(len(row) != n for row in cov):
        raise ValueError("cov must be a square matrix matching weights")
    marginal = [sum(cov[i][j] * weights[j] for j in range(n)) for i in range(n)]
    variance = sum(weights[i] * marginal[i] for i in range(n))
    if variance <= 0:
        raise ValueError("portfolio variance must be positive")
    return [weights[i] * marginal[i] / variance for i in range(n)]


def band_breach(actual_pct: float, target_pct: float) -> bool:
    """5/25 rebalancing rule.

    A sleeve with a target of 20% or more is out of band when it is 5 percentage
    points away; a smaller sleeve when it is 25% of its own target away. Using a
    relative band for small sleeves keeps them from being ignored until they are
    badly off, without flagging every large sleeve for small moves.
    """
    diff = abs(actual_pct - target_pct)
    if target_pct >= LARGE_SLEEVE_PCT:
        return diff >= ABSOLUTE_BAND_PP
    return diff > 0 and diff >= RELATIVE_BAND * target_pct
