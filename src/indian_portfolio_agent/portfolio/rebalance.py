"""
Build the rebalance view from positions already in memory. No database, no network.

Inputs are the holdings, each with a sleeve; the latest policy analysis per sector; the
risk band; and any value held outside the statement. Output is a deterministic report:
the same inputs always give the same flags and the same suggested amounts.
"""
from __future__ import annotations

from dataclasses import dataclass

from indian_portfolio_agent.api import schemas
from indian_portfolio_agent.portfolio import risk
from indian_portfolio_agent.portfolio.allocation import (
    MAX_TRIM_FRACTION,
    OPTION_POSITION_CAP_PCT,
    SECTOR_LIMIT_PCT,
    SINGLE_STOCK_CAP_PCT,
    SLEEVES,
    TARGETS,
    UNASSIGNED,
    UNMAPPED_SECTOR,
)
from indian_portfolio_agent.portfolio.sleeves import SectorView

_DIRECT_SLEEVES = ("policy", "option", UNASSIGNED)


@dataclass(frozen=True)
class PositionIn:
    isin: str
    name: str
    sector: str
    sleeve: str  # one of SLEEVES or UNASSIGNED
    sleeve_source: str  # "manual" | "derived"
    value: float
    buy_value: float


def _validated_external(external: dict[str, float]) -> dict[str, float]:
    out: dict[str, float] = {}
    for sleeve, value in external.items():
        if sleeve not in SLEEVES:
            raise ValueError(f"Unknown sleeve '{sleeve}'. Use one of: {', '.join(SLEEVES)}.")
        if value < 0:
            raise ValueError(f"External value for '{sleeve}' cannot be negative.")
        out[sleeve] = float(value)
    return out


def _cap_for(p: PositionIn, views: dict[str, SectorView]) -> tuple[float, str]:
    """Largest weight (% of portfolio) this direct stock may reach, and why."""
    if p.sleeve == "option":
        cap = min(SINGLE_STOCK_CAP_PCT, OPTION_POSITION_CAP_PCT)
        return cap, "option-sleeve bets are kept small"
    if p.sleeve == "policy":
        view = views.get(p.sector)
        if view is not None and view.max_position_pct is not None:
            cap = min(SINGLE_STOCK_CAP_PCT, view.max_position_pct)
            why = f"{p.sector} evidence stage {view.stage}"
            if view.headwind_axes:
                why += f"; headwinds: {', '.join(view.headwind_axes)}"
            return cap, why
    return SINGLE_STOCK_CAP_PCT, "single-stock limit"


def build_rebalance(
    snapshot: schemas.SnapshotOut,
    positions: list[PositionIn],
    risk_band: str,
    external: dict[str, float],
    views: dict[str, SectorView],
) -> schemas.RebalanceOut:
    if risk_band not in TARGETS:
        raise ValueError(f"Unknown risk band '{risk_band}'. Use one of: {', '.join(TARGETS)}.")
    ext = _validated_external(external)
    if not positions:
        raise ValueError("No holdings to analyse.")
    total = sum(p.value for p in positions) + sum(ext.values())
    if total <= 0:
        raise ValueError("Portfolio value must be positive.")

    def pct(value: float) -> float:
        return value / total * 100

    # ── sleeves ────────────────────────────────────────────────────────────
    value_by_sleeve = {s: ext.get(s, 0.0) for s in SLEEVES}
    unassigned_value = 0.0
    for p in positions:
        if p.sleeve in value_by_sleeve:
            value_by_sleeve[p.sleeve] += p.value
        else:
            unassigned_value += p.value

    targets = TARGETS[risk_band]
    sleeve_rows: list[schemas.SleeveRow] = []
    for s in SLEEVES:
        actual = pct(value_by_sleeve[s])
        target = targets[s]
        breached = risk.band_breach(actual, target)
        action = "hold" if not breached else ("add" if actual < target else "trim")
        sleeve_rows.append(schemas.SleeveRow(
            sleeve=s, target_pct=target, actual_pct=round(actual, 2),
            drift_pp=round(actual - target, 2), value=round(value_by_sleeve[s], 2),
            gap_value=round((target - actual) / 100 * total, 2), breached=breached, action=action,
        ))
    if unassigned_value > 0:
        sleeve_rows.append(schemas.SleeveRow(
            sleeve=UNASSIGNED, target_pct=None, actual_pct=round(pct(unassigned_value), 2),
            drift_pp=None, value=round(unassigned_value, 2), gap_value=None,
            breached=False, action="classify",
        ))

    # ── single-position caps (direct stocks only) ──────────────────────────
    direct = [p for p in positions if p.sleeve in _DIRECT_SLEEVES]
    flags: list[schemas.PositionFlag] = []
    for p in direct:
        weight = pct(p.value)
        cap, why = _cap_for(p, views)
        if weight <= cap + 1e-9:
            continue
        excess = (weight - cap) / 100 * total
        trim = min(excess, p.value * MAX_TRIM_FRACTION)
        flags.append(schemas.PositionFlag(
            isin=p.isin, name=p.name, sector=p.sector, sleeve=p.sleeve,
            weight_pct=round(weight, 2), cap_pct=round(cap, 2),
            excess_value=round(excess, 2), suggested_trim_value=round(trim, 2),
            unrealised_pnl_pct=round((p.value - p.buy_value) / p.buy_value * 100, 2) if p.buy_value else 0.0,
            reason=f"Above the {cap:.1f}% cap ({why}).",
        ))
    flags.sort(key=lambda f: -f.excess_value)

    # ── concentration (direct stocks only) ─────────────────────────────────
    direct_values = [p.value for p in direct]
    direct_total = sum(direct_values)
    sector_values: dict[str, float] = {}
    unmapped_value = 0.0
    for p in direct:
        if p.sector == UNMAPPED_SECTOR:
            unmapped_value += p.value
        else:
            sector_values[p.sector] = sector_values.get(p.sector, 0.0) + p.value
    shares = sorted(
        (
            schemas.SectorShare(
                sector=name, share_pct=round(v / direct_total * 100, 2),
                over_limit=v / direct_total * 100 > SECTOR_LIMIT_PCT,
            )
            for name, v in sector_values.items()
        ),
        key=lambda x: -x.share_pct,
    ) if direct_total > 0 else []
    concentration = schemas.Concentration(
        holdings_count=len(direct),
        effective_holdings=round(risk.effective_number(direct_values), 2),
        effective_sectors=round(risk.effective_number(list(sector_values.values())), 2),
        top3_share_pct=round(risk.top_n_share(direct_values, 3) * 100, 2),
        unmapped_pct=round(unmapped_value / direct_total * 100, 2) if direct_total > 0 else 0.0,
        sector_shares=shares,
    )

    # ── readable actions ───────────────────────────────────────────────────
    actions: list[str] = []
    for row in sorted((r for r in sleeve_rows if r.breached), key=lambda r: -abs(r.gap_value or 0)):
        if row.action == "add":
            actions.append(
                f"{row.sleeve}: {row.actual_pct:.1f}% vs target {row.target_pct:.0f}%. "
                f"Add about ₹{row.gap_value:,.0f}, using new money before selling anything."
            )
        else:
            actions.append(
                f"{row.sleeve}: {row.actual_pct:.1f}% vs target {row.target_pct:.0f}%. "
                f"About ₹{-(row.gap_value or 0):,.0f} over; trim, preferring lots held over 12 months."
            )
    for f in flags:
        actions.append(
            f"{f.name}: {f.weight_pct:.1f}% vs cap {f.cap_pct:.1f}%. Trim about "
            f"₹{f.suggested_trim_value:,.0f} (at most a third of the position per review)."
        )
    for share in shares:
        if share.over_limit:
            actions.append(
                f"{share.sector} is {share.share_pct:.1f}% of direct stocks (limit {SECTOR_LIMIT_PCT:.0f}%)."
            )
    if unassigned_value > 0:
        actions.append(
            f"{pct(unassigned_value):.1f}% of the portfolio is not in a sleeve. Run the sector analysis "
            "or assign sleeves by hand so the figures above are reliable."
        )

    notes = [
        "Sleeve targets cover the whole portfolio. Include assets held outside this statement "
        "(FDs, debt funds, gold) as external values, or ballast will look empty.",
        "The statement has no purchase dates, so tax on a trim cannot be estimated. Trim lots held "
        "over 12 months first and check the lots before selling.",
        "Position caps use the sector's evidence stage, not stage-level evidence for each company.",
        "Risk contribution is not shown: it needs price history, which is not stored yet.",
    ]
    if direct and all(views.get(p.sector) is None or views[p.sector].stage is None for p in direct):
        notes.append(
            "No sector in this portfolio has a staged analysis yet. Re-run the analysis to populate "
            "evidence stages; until then direct stocks stay unassigned."
        )

    assignments = [
        schemas.PositionAssignment(
            isin=p.isin, name=p.name, sector=p.sector, sleeve=p.sleeve,
            sleeve_source=p.sleeve_source, weight_pct=round(pct(p.value), 2),
        )
        for p in sorted(positions, key=lambda p: -p.value)
    ]
    return schemas.RebalanceOut(
        snapshot=snapshot, risk_band=risk_band, total_value=round(total, 2), sleeves=sleeve_rows,
        positions=assignments, position_flags=flags, concentration=concentration,
        actions=actions, notes=notes,
    )
