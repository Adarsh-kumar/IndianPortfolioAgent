"""Load a snapshot and its sector analysis from storage, then build the rebalance view."""
from __future__ import annotations

from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session

from indian_portfolio_agent.api import schemas
from indian_portfolio_agent.db.models import Holding, HoldingSleeve, Security
from indian_portfolio_agent.portfolio.allocation import UNMAPPED_SECTOR
from indian_portfolio_agent.portfolio.rebalance import PositionIn, build_rebalance
from indian_portfolio_agent.portfolio.service import list_snapshots, snapshot_out
from indian_portfolio_agent.portfolio.sleeves import default_sleeve, load_sector_views


def get_rebalance(
    session: Session,
    user_id: str,
    risk_band: str,
    external: dict[str, float],
    snapshot_id: int | None,
    outputs_dir: Path,
) -> schemas.RebalanceOut | None:
    """Rebalance view for a snapshot (default: newest). ``None`` if there is no such snapshot.

    Raises ValueError for input the view cannot use (the API turns it into a 422).
    """
    snaps = list_snapshots(session, user_id)
    if not snaps:
        return None
    snap = next((s for s in snaps if s.id == snapshot_id), None) if snapshot_id else snaps[0]
    if snap is None:
        return None

    rows = list(session.scalars(select(Holding).where(Holding.snapshot_id == snap.id)))
    isins = [h.isin for h in rows]
    securities = {s.isin: s for s in session.scalars(select(Security).where(Security.isin.in_(isins)))}
    manual = {
        r.isin: r.sleeve for r in session.scalars(
            select(HoldingSleeve).where(HoldingSleeve.user_id == user_id, HoldingSleeve.isin.in_(isins))
        )
    }
    views = load_sector_views(outputs_dir)

    positions: list[PositionIn] = []
    for h in rows:
        sec = securities.get(h.isin)
        sector = sec.canonical_sector if sec else UNMAPPED_SECTOR
        if h.isin in manual:
            sleeve, source = manual[h.isin], "manual"
        else:
            sleeve, source = default_sleeve(h.name, sector, views), "derived"
        positions.append(PositionIn(
            isin=h.isin, name=h.name, sector=sector, sleeve=sleeve, sleeve_source=source,
            value=h.closing_value, buy_value=h.buy_value,
        ))
    return build_rebalance(snapshot_out(session, snap), positions, risk_band, external, views)
