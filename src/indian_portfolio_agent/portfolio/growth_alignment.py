"""
Standard Growth PMS portfolio alignment engine. Pure Python, no DB or web I/O.

Implements Milestone 1 of docs/pms_prd.md:
- Tracking position filter (max(buy_value, value) < min_analysis_inr)
- Growth sleeves: core, compounders, policy_cyclical, contra_early, ballast (+ tracking)
- Company + sector combined single-stock caps & 1/3 review trims
- Drawdown / loser triage (flag broken cash/growth losers)
- Sprawl & tail-position consolidation flags
- Upstream macro-factor cluster exposure
- Ranked capital deployment suggestions across underweight sleeves & watchlist
"""
from __future__ import annotations

from dataclasses import dataclass, field

from indian_portfolio_agent.portfolio import risk
from indian_portfolio_agent.portfolio.allocation import (
    GROWTH_SLEEVES,
    GROWTH_TARGETS,
    MAX_TRIM_FRACTION,
    OPTION_POSITION_CAP_PCT,
    SECTOR_LIMIT_PCT,
    SINGLE_STOCK_CAP_PCT,
    TRACKING,
    UNASSIGNED,
    UNMAPPED_SECTOR,
    StrategyProfile,
)
from indian_portfolio_agent.portfolio.sleeves import _BALLAST_RE, SectorView, is_fund

_BUY_RATINGS = frozenset({"BUY", "STRONG_BUY"})
_CONTRA_RATINGS = frozenset({"HOLD", "CAUTIOUS", "AVOID"})
_ACTIVE_DIRECT_SLEEVES = ("compounders", "policy_cyclical", "contra_early", UNASSIGNED)

# Fallback sector -> upstream macro cluster mapping when company-level tags are absent.
_DEFAULT_SECTOR_CLUSTERS: dict[str, tuple[str, ...]] = {
    "Manufacturing": ("china_supply",),
    "Pharmaceuticals": ("china_supply", "us_export"),
    "Steel & Metals": ("china_supply",),
    "Energy & Power": ("china_supply", "govt_capex"),
    "Banking & Finance": ("rate_credit",),
    "Housing & Real Estate": ("rate_credit",),
    "Automotive": ("rate_credit", "china_supply"),
    "Capital Markets": ("rate_credit",),
    "Defence": ("govt_capex",),
    "Infrastructure": ("govt_capex",),
    "Water & Sanitation": ("govt_capex",),
    "Digital & IT Services": ("us_export",),
    "Textiles & Apparel": ("us_export",),
    "Media & Entertainment": ("domestic_consumption",),
    "Consumer Goods": ("domestic_consumption",),
}


@dataclass(frozen=True)
class CompanyView:
    """Deterministic company-level scorecard summary attached to an ISIN/ticker."""

    isin: str
    company_stage: int
    learning_score: float
    garp_score: int
    company_cap_pct: float
    broken_link_flags: tuple[str, ...] = ()
    macro_clusters: tuple[str, ...] = ()
    provenance: str = "indexed"


@dataclass(frozen=True)
class GrowthHoldingIn:
    isin: str
    name: str
    sector: str
    value: float
    buy_value: float
    manual_sleeve: str | None = None


@dataclass(frozen=True)
class WatchlistCandidate:
    isin: str
    name: str
    sector: str
    target_sleeve: str = "compounders"


@dataclass(frozen=True)
class GrowthSleeveRow:
    sleeve: str
    target_pct: float | None
    actual_pct: float
    drift_pp: float | None
    value: float
    gap_value: float | None
    breached: bool
    action: str


@dataclass(frozen=True)
class GrowthPositionFlag:
    isin: str
    name: str
    sector: str
    sleeve: str
    weight_pct: float
    cap_pct: float
    excess_value: float
    suggested_trim_value: float
    unrealised_pnl_pct: float
    reason: str


@dataclass(frozen=True)
class LoserTriageItem:
    isin: str
    name: str
    sector: str
    sleeve: str
    weight_pct: float
    unrealised_pnl_pct: float
    unrealised_pnl: float
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class FactorClusterItem:
    cluster: str
    value: float
    share_pct: float
    over_limit: bool
    holdings_count: int


@dataclass(frozen=True)
class DeploymentIdea:
    isin: str
    name: str
    sector: str
    target_sleeve: str
    source: str  # "existing_holding" | "watchlist"
    current_weight_pct: float
    max_cap_pct: float
    headroom_value: float
    priority_score: float
    rationale: str


@dataclass(frozen=True)
class GrowthAlignmentOut:
    risk_band: str
    total_value: float
    active_direct_count: int
    sprawl_over_limit: bool
    contra_ceiling_breached: bool
    contra_actual_pct: float
    sleeves: list[GrowthSleeveRow]
    tracking_holdings: list[str]
    tail_holdings: list[str]
    position_flags: list[GrowthPositionFlag]
    loser_triage: list[LoserTriageItem]
    factor_clusters: list[FactorClusterItem]
    deployment_ideas: list[DeploymentIdea]
    effective_holdings: float
    effective_sectors: float
    actions: list[str] = field(default_factory=list)


def is_tracking_position(value: float, buy_value: float, min_analysis_inr: float) -> bool:
    """True when both invested cost and current value sit below the tracking floor."""
    return max(value, buy_value) < min_analysis_inr


def classify_growth_sleeve(
    h: GrowthHoldingIn,
    views: dict[str, SectorView],
    company_views: dict[str, CompanyView],
    profile: StrategyProfile,
) -> tuple[str, str]:
    """Return ``(sleeve, source)`` for one holding."""
    if h.manual_sleeve:
        return h.manual_sleeve, "manual"
    if is_tracking_position(h.value, h.buy_value, profile.min_analysis_inr):
        return TRACKING, "derived"
    if is_fund(h.name, h.isin):
        return ("ballast" if _BALLAST_RE.search(h.name) else "core"), "derived"

    sec_view = views.get(h.sector)
    comp = company_views.get(h.isin)

    if comp is not None:
        sec_secular = sec_view is not None and sec_view.structural_theme == "SECULAR_TAILWIND"
        sec_non_headwind = sec_view is None or sec_view.axis_regime != "HEADWIND"
        sec_contra = (
            sec_view is not None
            and sec_view.rating in _CONTRA_RATINGS
            and not (sec_secular and sec_non_headwind and comp.company_stage >= 3)
        )
        if (
            "value_trap_risk" in comp.broken_link_flags
            or comp.company_stage == 0
            or sec_contra
        ):
            return "contra_early", "derived"
        if (
            comp.company_stage >= 3
            and "qual_without_cash" not in comp.broken_link_flags
            and (sec_view is None or sec_view.rating in _BUY_RATINGS or (sec_secular and sec_non_headwind))
        ):
            return "compounders", "derived"
        return "policy_cyclical", "derived"

    if sec_view is None or sec_view.stage is None:
        return UNASSIGNED, "derived"
    if sec_view.stage >= 2 and sec_view.rating in _BUY_RATINGS:
        return "policy_cyclical", "derived"
    return "contra_early", "derived"


def _cap_for(
    h: GrowthHoldingIn,
    sleeve: str,
    views: dict[str, SectorView],
    company_views: dict[str, CompanyView],
) -> tuple[float, str]:
    if sleeve == "contra_early":
        return min(SINGLE_STOCK_CAP_PCT, OPTION_POSITION_CAP_PCT), "contra/early bets capped at 2%"

    caps: list[float] = [SINGLE_STOCK_CAP_PCT]
    reasons: list[str] = []

    sec = views.get(h.sector)
    if sec is not None and sec.max_position_pct is not None:
        caps.append(sec.max_position_pct)
        reasons.append(f"{h.sector} stage {sec.stage}")
        if sec.headwind_axes:
            reasons[-1] += f" ({', '.join(sec.headwind_axes)})"

    comp = company_views.get(h.isin)
    if comp is not None:
        caps.append(comp.company_cap_pct)
        reasons.append(f"company stage {comp.company_stage}")

    return min(caps), "; ".join(reasons) if reasons else "single-stock limit"


def _validate_external(external: dict[str, float]) -> dict[str, float]:
    out: dict[str, float] = {}
    for sleeve, value in external.items():
        if sleeve not in GROWTH_SLEEVES:
            raise ValueError(f"Unknown growth sleeve '{sleeve}'.")
        if value < 0:
            raise ValueError(f"External value for '{sleeve}' cannot be negative.")
        out[sleeve] = float(value)
    return out


def evaluate_growth_portfolio(
    holdings: list[GrowthHoldingIn],
    views: dict[str, SectorView],
    company_views: dict[str, CompanyView] | None = None,
    *,
    external: dict[str, float] | None = None,
    watchlist: list[WatchlistCandidate] | None = None,
    profile: StrategyProfile | None = None,
) -> GrowthAlignmentOut:
    """Evaluate portfolio alignment against standard growth PMS rules."""
    prof = profile or StrategyProfile()
    if prof.risk_band not in GROWTH_TARGETS:
        raise ValueError(f"Unknown risk band '{prof.risk_band}'.")
    if not holdings:
        raise ValueError("No holdings to analyse.")

    cviews = company_views or {}
    ext = _validate_external(external or {})
    total = sum(h.value for h in holdings) + sum(ext.values())
    if total <= 0:
        raise ValueError("Portfolio value must be positive.")

    def pct(v: float) -> float:
        return v / total * 100.0

    # ── 1. Classify holdings into growth sleeves ─────────────────────────────
    classified: list[tuple[GrowthHoldingIn, str, str]] = []
    by_sleeve: dict[str, float] = {s: ext.get(s, 0.0) for s in GROWTH_SLEEVES}
    tracking_val = 0.0
    unassigned_val = 0.0
    tracking_names: list[str] = []

    for h in holdings:
        sleeve, src = classify_growth_sleeve(h, views, cviews, prof)
        classified.append((h, sleeve, src))
        if sleeve in by_sleeve:
            by_sleeve[sleeve] += h.value
        elif sleeve == TRACKING:
            tracking_val += h.value
            tracking_names.append(h.name)
        else:
            unassigned_val += h.value

    targets = GROWTH_TARGETS[prof.risk_band]
    sleeve_rows: list[GrowthSleeveRow] = []
    for s in GROWTH_SLEEVES:
        actual = pct(by_sleeve[s])
        target = targets[s]
        breached = risk.band_breach(actual, target)
        action = "hold" if not breached else ("add" if actual < target else "trim")
        sleeve_rows.append(GrowthSleeveRow(
            sleeve=s,
            target_pct=target,
            actual_pct=round(actual, 2),
            drift_pp=round(actual - target, 2),
            value=round(by_sleeve[s], 2),
            gap_value=round((target - actual) / 100.0 * total, 2),
            breached=breached,
            action=action,
        ))
    if unassigned_val > 0:
        sleeve_rows.append(GrowthSleeveRow(
            sleeve=UNASSIGNED, target_pct=None, actual_pct=round(pct(unassigned_val), 2),
            drift_pp=None, value=round(unassigned_val, 2), gap_value=None,
            breached=False, action="classify",
        ))
    if tracking_val > 0:
        sleeve_rows.append(GrowthSleeveRow(
            sleeve=TRACKING, target_pct=None, actual_pct=round(pct(tracking_val), 2),
            drift_pp=None, value=round(tracking_val, 2), gap_value=None,
            breached=False, action="monitor",
        ))

    contra_actual = round(pct(by_sleeve["contra_early"]), 2)
    contra_ceiling_breached = contra_actual > prof.contra_ceiling_pct

    # ── 2. Active direct stocks: caps, sprawl, tails, loser triage ──────────
    active_direct = [(h, s) for h, s, _ in classified if s in _ACTIVE_DIRECT_SLEEVES]
    active_values = [h.value for h, _ in active_direct]
    active_total = sum(active_values)
    sprawl_over_limit = len(active_direct) > prof.target_max_active_holdings

    flags: list[GrowthPositionFlag] = []
    tails: list[str] = []
    losers: list[LoserTriageItem] = []

    for h, sleeve in active_direct:
        wt = pct(h.value)
        pnl_pct = ((h.value - h.buy_value) / h.buy_value * 100.0) if h.buy_value > 0 else 0.0
        if wt < prof.tail_position_pct:
            tails.append(h.name)

        cap, why = _cap_for(h, sleeve, views, cviews)
        if wt > cap + 1e-9:
            excess = (wt - cap) / 100.0 * total
            trim = min(excess, h.value * MAX_TRIM_FRACTION)
            flags.append(GrowthPositionFlag(
                isin=h.isin, name=h.name, sector=h.sector, sleeve=sleeve,
                weight_pct=round(wt, 2), cap_pct=round(cap, 2),
                excess_value=round(excess, 2), suggested_trim_value=round(trim, 2),
                unrealised_pnl_pct=round(pnl_pct, 2),
                reason=f"Above {cap:.1f}% cap ({why}).",
            ))

        # Loser triage: deep drawdown + thesis/cash/macro stress
        if pnl_pct <= prof.loser_triage_pnl_pct:
            reasons: list[str] = []
            comp = cviews.get(h.isin)
            sec = views.get(h.sector)
            if comp is not None and comp.broken_link_flags:
                reasons.extend(comp.broken_link_flags)
            if sec is not None and sec.axis_regime == "HEADWIND":
                reasons.append("sector_macro_headwind")
            if sleeve == "contra_early":
                reasons.append("contra_early_sleeve")
            if reasons:
                losers.append(LoserTriageItem(
                    isin=h.isin, name=h.name, sector=h.sector, sleeve=sleeve,
                    weight_pct=round(wt, 2), unrealised_pnl_pct=round(pnl_pct, 2),
                    unrealised_pnl=round(h.value - h.buy_value, 2),
                    reasons=tuple(dict.fromkeys(reasons)),
                ))

    flags.sort(key=lambda f: -f.excess_value)
    losers.sort(key=lambda x: x.unrealised_pnl)

    # ── 3. Sector & macro-factor cluster concentration ──────────────────────
    sector_vals: dict[str, float] = {}
    cluster_vals: dict[str, float] = {}
    cluster_counts: dict[str, int] = {}
    for h, _ in active_direct:
        if h.sector != UNMAPPED_SECTOR:
            sector_vals[h.sector] = sector_vals.get(h.sector, 0.0) + h.value
        comp = cviews.get(h.isin)
        clusters = (
            comp.macro_clusters
            if (comp is not None and comp.macro_clusters)
            else _DEFAULT_SECTOR_CLUSTERS.get(h.sector, ())
        )
        for cl in clusters:
            cluster_vals[cl] = cluster_vals.get(cl, 0.0) + h.value
            cluster_counts[cl] = cluster_counts.get(cl, 0) + 1

    factor_clusters = sorted(
        (
            FactorClusterItem(
                cluster=cl,
                value=round(v, 2),
                share_pct=round(v / active_total * 100.0, 2) if active_total > 0 else 0.0,
                over_limit=(v / active_total * 100.0 > prof.factor_cluster_limit_pct) if active_total > 0 else False,
                holdings_count=cluster_counts[cl],
            )
            for cl, v in cluster_vals.items()
        ),
        key=lambda c: -c.share_pct,
    )

    # ── 4. Capital deployment ranker (underweight sleeves + quality + watchlist)
    sleeve_gaps = {r.sleeve: (r.gap_value or 0.0) for r in sleeve_rows}
    held_isins = {h.isin for h in holdings}
    candidates: list[DeploymentIdea] = []

    for h, sleeve in active_direct:
        if sleeve not in ("compounders", "policy_cyclical"):
            continue
        wt = pct(h.value)
        cap, _ = _cap_for(h, sleeve, views, cviews)
        if wt >= cap - 0.25:
            continue
        headroom = (cap - wt) / 100.0 * total
        comp = cviews.get(h.isin)
        sec = views.get(h.sector)
        comp_score = comp.learning_score if comp else 50.0
        garp_bonus = (comp.garp_score * 5.0) if comp else 0.0
        macro_bonus = ((sec.net_macro_score or 0.0) * 0.15) if sec else 0.0
        gap_bonus = 15.0 if sleeve_gaps.get(sleeve, 0.0) > 0 else 0.0
        prio = round(comp_score + garp_bonus + macro_bonus + gap_bonus, 1)
        candidates.append(DeploymentIdea(
            isin=h.isin, name=h.name, sector=h.sector, target_sleeve=sleeve,
            source="existing_holding", current_weight_pct=round(wt, 2),
            max_cap_pct=round(cap, 2), headroom_value=round(headroom, 2),
            priority_score=prio,
            rationale=f"Below {cap:.1f}% cap in {sleeve} (score {comp_score:.0f}).",
        ))

    for w in watchlist or ():
        if w.isin in held_isins:
            continue
        comp = cviews.get(w.isin)
        sec = views.get(w.sector)
        if comp is not None and "value_trap_risk" in comp.broken_link_flags:
            continue
        cap = comp.company_cap_pct if comp else (
            sec.max_position_pct if (sec and sec.max_position_pct is not None) else 2.0
        )
        cap = min(SINGLE_STOCK_CAP_PCT, cap)
        headroom = cap / 100.0 * total
        comp_score = comp.learning_score if comp else 55.0
        garp_bonus = (comp.garp_score * 5.0) if comp else 0.0
        macro_bonus = ((sec.net_macro_score or 0.0) * 0.15) if sec else 0.0
        gap_bonus = 15.0 if sleeve_gaps.get(w.target_sleeve, 0.0) > 0 else 0.0
        prio = round(comp_score + garp_bonus + macro_bonus + gap_bonus, 1)
        candidates.append(DeploymentIdea(
            isin=w.isin, name=w.name, sector=w.sector, target_sleeve=w.target_sleeve,
            source="watchlist", current_weight_pct=0.0,
            max_cap_pct=round(cap, 2), headroom_value=round(headroom, 2),
            priority_score=prio,
            rationale=f"Watchlist candidate for {w.target_sleeve} (cap {cap:.1f}%).",
        ))

    candidates.sort(key=lambda d: -d.priority_score)

    # ── 5. Summary actions ───────────────────────────────────────────────────
    actions: list[str] = []
    if contra_ceiling_breached:
        actions.append(
            f"contra_early is {contra_actual:.1f}% vs {prof.contra_ceiling_pct:.0f}% ceiling: "
            "cap new contrarian bets and rotate into compounders."
        )
    if sprawl_over_limit:
        actions.append(
            f"{len(active_direct)} active direct stocks exceeds target {prof.target_max_active_holdings}; "
            f"{len(tails)} tail position(s) below {prof.tail_position_pct:.1f}% can be consolidated."
        )
    for item in losers:
        actions.append(
            f"Loser triage: {item.name} ({item.unrealised_pnl_pct:.1f}%) flagged for "
            f"{', '.join(item.reasons)} — review thesis before adding."
        )
    for fc in factor_clusters:
        if fc.over_limit:
            actions.append(
                f"Macro cluster '{fc.cluster}' is {fc.share_pct:.1f}% of active equity "
                f"(limit {prof.factor_cluster_limit_pct:.0f}%)."
            )
    if active_total > 0:
        for s_name, s_val in sorted(sector_vals.items(), key=lambda kv: -kv[1]):
            if s_val / active_total * 100.0 > SECTOR_LIMIT_PCT:
                actions.append(
                    f"Sector '{s_name}' is {s_val / active_total * 100.0:.1f}% of active equity "
                    f"(limit {SECTOR_LIMIT_PCT:.0f}%)."
                )

    return GrowthAlignmentOut(
        risk_band=prof.risk_band,
        total_value=round(total, 2),
        active_direct_count=len(active_direct),
        sprawl_over_limit=sprawl_over_limit,
        contra_ceiling_breached=contra_ceiling_breached,
        contra_actual_pct=contra_actual,
        sleeves=sleeve_rows,
        tracking_holdings=tracking_names,
        tail_holdings=tails,
        position_flags=flags,
        loser_triage=losers,
        factor_clusters=factor_clusters,
        deployment_ideas=candidates,
        effective_holdings=round(risk.effective_number(active_values), 2),
        effective_sectors=round(risk.effective_number(list(sector_vals.values())), 2),
        actions=actions,
    )
