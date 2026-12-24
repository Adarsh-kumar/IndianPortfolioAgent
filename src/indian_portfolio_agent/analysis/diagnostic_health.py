"""
Pure-Python B2B portfolio diagnostic health scorer and SEBI-light fragility radar.
No database, network, or web I/O.

Implements Phase 0 of docs/b2b_macro_diagnostic_prd.md:
- Composite Portfolio Health Score (0-100) across 5 deterministic sub-scores
- Pre-computed coverage accounting (`scored_coverage_pct`, `unscored_tail`, `quarantined`)
- Ranked diagnostic fragility alerts without buy/sell stock recommendations
"""
from __future__ import annotations

from dataclasses import dataclass

from indian_portfolio_agent.portfolio.allocation import (
    SECTOR_LIMIT_PCT,
    TRACKING,
    StrategyProfile,
)
from indian_portfolio_agent.portfolio.growth_alignment import (
    CompanyView,
    GrowthAlignmentOut,
    GrowthHoldingIn,
    is_tracking_position,
)
from indian_portfolio_agent.portfolio.sleeves import SectorView, is_fund

HEALTH_WEIGHTS: dict[str, float] = {
    "stage_quality": 0.30,
    "cash_integrity": 0.25,
    "macro_diversification": 0.20,
    "sleeve_balance": 0.15,
    "sizing_discipline": 0.10,
}

_STAGE_TO_PCT = {0: 0.0, 1: 25.0, 2: 50.0, 3: 75.0, 4: 100.0}
_SCORE_TARGET_SLEEVES = ("core", "compounders", "policy_cyclical", "contra_early", "ballast")


@dataclass(frozen=True)
class DiagnosticSubScore:
    dimension: str
    score: float
    weight_pct: float
    summary: str


@dataclass(frozen=True)
class DiagnosticRisk:
    severity: str  # "high" | "medium" | "low"
    code: str
    title: str
    detail: str
    affected_value: float
    affected_pct: float


@dataclass(frozen=True)
class PortfolioHealthOut:
    composite_score: float
    sub_scores: tuple[DiagnosticSubScore, ...]
    scored_coverage_pct: float
    unscored_tail_count: int
    unscored_tail_value: float
    quarantined_count: int
    top_risks: tuple[DiagnosticRisk, ...]


def _clamp_100(val: float) -> float:
    return round(max(0.0, min(100.0, val)), 1)


def assess_portfolio_health(
    alignment: GrowthAlignmentOut,
    holdings: list[GrowthHoldingIn],
    company_views: dict[str, CompanyView],
    sector_views: dict[str, SectorView],
    *,
    unscored_tail_isins: frozenset[str] = frozenset(),
    quarantined_isins: frozenset[str] = frozenset(),
    profile: StrategyProfile | None = None,
) -> PortfolioHealthOut:
    """Compute deterministic 0-100 health score, coverage stats, and diagnostic risks."""
    prof = profile or StrategyProfile()
    total_val = alignment.total_value

    active_direct: list[GrowthHoldingIn] = []
    scored_direct: list[GrowthHoldingIn] = []
    fund_holdings: list[GrowthHoldingIn] = []
    unscored_val = 0.0
    quarantined_count = 0

    for h in holdings:
        if is_tracking_position(h.value, h.buy_value, prof.min_analysis_inr):
            continue
        if is_fund(h.name, h.isin):
            fund_holdings.append(h)
            continue
        active_direct.append(h)
        if h.isin in quarantined_isins:
            quarantined_count += 1
        elif h.isin in company_views and h.isin not in unscored_tail_isins:
            scored_direct.append(h)
        else:
            unscored_val += h.value

    scored_direct_val = sum(h.value for h in scored_direct)
    non_tracking_val = sum(h.value for h in active_direct) + sum(h.value for h in fund_holdings)
    covered_val = scored_direct_val + sum(h.value for h in fund_holdings)
    coverage_pct = round((covered_val / non_tracking_val * 100.0), 1) if non_tracking_val > 0 else 100.0

    # 1. Stage quality (30%): value-weighted stage maturity across scored active direct holdings
    if scored_direct_val > 0:
        stage_num = sum(
            h.value * _STAGE_TO_PCT.get(company_views[h.isin].company_stage, 0.0)
            for h in scored_direct
        )
        stage_score = _clamp_100(stage_num / scored_direct_val)
    else:
        stage_score = 75.0 if fund_holdings else 50.0

    # 2. Cash integrity (25%): penalize value traps, cash-lagging growth, and extreme valuations
    trap_val = 0.0
    cash_lag_val = 0.0
    perfection_val = 0.0
    if scored_direct_val > 0:
        for h in scored_direct:
            flags = set(company_views[h.isin].broken_link_flags)
            if "value_trap_risk" in flags:
                trap_val += h.value
            elif "qual_without_cash" in flags:
                cash_lag_val += h.value
            if "priced_for_perfection" in flags:
                perfection_val += h.value
        cash_penalty = (
            90.0 * (trap_val / scored_direct_val)
            + 45.0 * (cash_lag_val / scored_direct_val)
            + 25.0 * (perfection_val / scored_direct_val)
        )
        cash_score = _clamp_100(100.0 - cash_penalty)
    else:
        cash_score = 100.0

    # 3. Macro diversification (20%): penalize factor clusters > 30% and sectors > 25%
    cluster_penalty = 0.0
    for fc in alignment.factor_clusters:
        if fc.share_pct > prof.factor_cluster_limit_pct:
            cluster_penalty += (fc.share_pct - prof.factor_cluster_limit_pct) * 0.6
    cluster_penalty = min(70.0, cluster_penalty)

    active_total = sum(h.value for h in active_direct)
    sector_vals: dict[str, float] = {}
    for h in active_direct:
        sector_vals[h.sector] = sector_vals.get(h.sector, 0.0) + h.value
    sector_penalty = 0.0
    if active_total > 0:
        for s_val in sector_vals.values():
            s_pct = s_val / active_total * 100.0
            if s_pct > SECTOR_LIMIT_PCT:
                sector_penalty += s_pct - SECTOR_LIMIT_PCT
    sector_penalty = min(30.0, sector_penalty)
    macro_score = _clamp_100(100.0 - cluster_penalty - sector_penalty)

    # 4. Sleeve balance (15%): L1/2 drift across the 5 growth sleeves + contra ceiling breach
    l1_drift = sum(
        abs(s.drift_pp)
        for s in alignment.sleeves
        if s.sleeve in _SCORE_TARGET_SLEEVES and s.drift_pp is not None
    )
    contra_penalty = 15.0 if alignment.contra_ceiling_breached else 0.0
    sleeve_score = _clamp_100(100.0 - (l1_drift / 2.0) - contra_penalty)

    # 5. Sizing discipline (10%): over-cap excess weight + excess stock sprawl
    total_excess_val = sum(f.excess_value for f in alignment.position_flags)
    excess_pct = (total_excess_val / total_val * 100.0) if total_val > 0 else 0.0
    sprawl_excess = max(0, alignment.active_direct_count - prof.target_max_active_holdings)
    sizing_score = _clamp_100(100.0 - (excess_pct * 2.5) - min(25.0, float(sprawl_excess)))

    composite = round(
        HEALTH_WEIGHTS["stage_quality"] * stage_score
        + HEALTH_WEIGHTS["cash_integrity"] * cash_score
        + HEALTH_WEIGHTS["macro_diversification"] * macro_score
        + HEALTH_WEIGHTS["sleeve_balance"] * sleeve_score
        + HEALTH_WEIGHTS["sizing_discipline"] * sizing_score,
        1,
    )

    sub_scores = (
        DiagnosticSubScore(
            dimension="stage_quality",
            score=stage_score,
            weight_pct=HEALTH_WEIGHTS["stage_quality"] * 100.0,
            summary=f"{len(scored_direct)} scored direct holdings evaluated across Stages 0-4.",
        ),
        DiagnosticSubScore(
            dimension="cash_integrity",
            score=cash_score,
            weight_pct=HEALTH_WEIGHTS["cash_integrity"] * 100.0,
            summary=(
                f"₹{trap_val + cash_lag_val:,.0f} flagged for value-trap or cash-conversion lag."
                if (trap_val + cash_lag_val) > 0
                else "No active broken cash-conversion or value-trap flags."
            ),
        ),
        DiagnosticSubScore(
            dimension="macro_diversification",
            score=macro_score,
            weight_pct=HEALTH_WEIGHTS["macro_diversification"] * 100.0,
            summary=f"{sum(1 for c in alignment.factor_clusters if c.over_limit)} macro cluster(s) above {prof.factor_cluster_limit_pct:.0f}% ceiling.",
        ),
        DiagnosticSubScore(
            dimension="sleeve_balance",
            score=sleeve_score,
            weight_pct=HEALTH_WEIGHTS["sleeve_balance"] * 100.0,
            summary=f"Contra/early weight {alignment.contra_actual_pct:.1f}% vs {prof.contra_ceiling_pct:.0f}% ceiling.",
        ),
        DiagnosticSubScore(
            dimension="sizing_discipline",
            score=sizing_score,
            weight_pct=HEALTH_WEIGHTS["sizing_discipline"] * 100.0,
            summary=f"{len(alignment.position_flags)} position cap breach(es); {alignment.active_direct_count} active direct stocks.",
        ),
    )

    # Pure diagnostic fragility alerts (zero buy/sell stock tips)
    risks: list[DiagnosticRisk] = []
    if alignment.contra_ceiling_breached:
        contra_row = next((s for s in alignment.sleeves if s.sleeve == "contra_early"), None)
        c_val = contra_row.value if contra_row else 0.0
        risks.append(DiagnosticRisk(
            severity="high",
            code="CONTRA_CEILING_BREACH",
            title="High Exposure to Contra / Unproven Holdings",
            detail=(
                f"{alignment.contra_actual_pct:.1f}% of portfolio sits in contra_early vs "
                f"{prof.contra_ceiling_pct:.0f}% prudent ceiling."
            ),
            affected_value=round(c_val, 2),
            affected_pct=alignment.contra_actual_pct,
        ))

    if trap_val > 0 and total_val > 0:
        pct = round(trap_val / total_val * 100.0, 2)
        risks.append(DiagnosticRisk(
            severity="high",
            code="BROKEN_LINK_VALUE_TRAP",
            title="Holdings Flagged for Value-Trap Risk",
            detail="Weak YoY growth paired with poor cash conversion or compressed ROCE.",
            affected_value=round(trap_val, 2),
            affected_pct=pct,
        ))

    if cash_lag_val > 0 and total_val > 0:
        pct = round(cash_lag_val / total_val * 100.0, 2)
        risks.append(DiagnosticRisk(
            severity="medium",
            code="BROKEN_LINK_CASH_LAG",
            title="Profit/Moat Signals Without Cash Conversion",
            detail="Reported execution or qualification is not yet backed by CFO/working-capital cash release.",
            affected_value=round(cash_lag_val, 2),
            affected_pct=pct,
        ))

    for fc in alignment.factor_clusters:
        if fc.over_limit:
            risks.append(DiagnosticRisk(
                severity="high" if fc.share_pct >= 50.0 else "medium",
                code="MACRO_CLUSTER_CONCENTRATION",
                title=f"Crowded '{fc.cluster}' Macro Sensitivity",
                detail=(
                    f"{fc.share_pct:.1f}% of active equity across {fc.holdings_count} holdings shares "
                    f"'{fc.cluster}' exposure (limit {prof.factor_cluster_limit_pct:.0f}%)."
                ),
                affected_value=fc.value,
                affected_pct=fc.share_pct,
            ))

    if alignment.position_flags and total_val > 0:
        risks.append(DiagnosticRisk(
            severity="medium",
            code="OVER_CAP_CONCENTRATION",
            title=f"{len(alignment.position_flags)} Holding(s) Exceeding Risk Cap",
            detail="Position weights exceed stage- and valuation-adjusted single-stock risk limits.",
            affected_value=round(total_excess_val, 2),
            affected_pct=round(excess_pct, 2),
        ))

    core_ballast_pct = sum(
        s.actual_pct for s in alignment.sleeves if s.sleeve in {"core", "ballast"}
    )
    if core_ballast_pct < 15.0:
        core_ballast_val = sum(
            s.value for s in alignment.sleeves if s.sleeve in {"core", "ballast"}
        )
        risks.append(DiagnosticRisk(
            severity="medium",
            code="MISSING_CORE_BALLAST",
            title="Thin Index Core & Defensive Ballast",
            detail=f"Core ETF + Ballast weight is {core_ballast_pct:.1f}% of total portfolio.",
            affected_value=round(core_ballast_val, 2),
            affected_pct=round(core_ballast_pct, 2),
        ))

    if alignment.sprawl_over_limit and total_val > 0:
        risks.append(DiagnosticRisk(
            severity="medium",
            code="PORTFOLIO_SPRAWL",
            title="Over-Fragmented Direct Stock Count",
            detail=(
                f"{alignment.active_direct_count} active direct stocks vs "
                f"{prof.target_max_active_holdings} target ({len(alignment.tail_holdings)} sub-1.5% tail lines)."
            ),
            affected_value=round(active_total, 2),
            affected_pct=round(active_total / total_val * 100.0, 2),
        ))

    if unscored_val > 0 and non_tracking_val > 0:
        u_count = sum(1 for h in active_direct if h.isin in unscored_tail_isins)
        risks.append(DiagnosticRisk(
            severity="low",
            code="UNSCORED_TAIL_COVERAGE",
            title="Holdings Outside Pre-Computed Universe",
            detail=(
                f"{u_count} active holding(s) lack pre-computed financials in the current snapshot "
                f"({coverage_pct:.1f}% of portfolio value covered)."
            ),
            affected_value=round(unscored_val, 2),
            affected_pct=round(unscored_val / non_tracking_val * 100.0, 2),
        ))

    severity_rank = {"high": 0, "medium": 1, "low": 2}
    risks.sort(key=lambda r: (severity_rank.get(r.severity, 3), -r.affected_pct))

    return PortfolioHealthOut(
        composite_score=composite,
        sub_scores=sub_scores,
        scored_coverage_pct=coverage_pct,
        unscored_tail_count=sum(1 for h in active_direct if h.isin in unscored_tail_isins),
        unscored_tail_value=round(unscored_val, 2),
        quarantined_count=quarantined_count,
        top_risks=tuple(risks),
    )
