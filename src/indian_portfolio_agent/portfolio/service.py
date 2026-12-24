"""Build the portfolio view from stored snapshots. Pure reads + arithmetic, no I/O beyond the DB."""
from __future__ import annotations

from collections import defaultdict

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from indian_portfolio_agent.api.schemas import (
    HoldingOut,
    PortfolioOut,
    SectorWeight,
    SnapshotOut,
    Totals,
)
from indian_portfolio_agent.db.models import Holding, HoldingNote, Security, Snapshot


def _pct(part: float, whole: float) -> float:
    return round(part / whole * 100, 2) if whole else 0.0


def snapshot_out(session: Session, snap: Snapshot) -> SnapshotOut:
    count = session.scalar(select(func.count()).select_from(Holding).where(Holding.snapshot_id == snap.id))
    return SnapshotOut(
        id=snap.id, as_of_date=snap.as_of_date, uploaded_at=snap.uploaded_at, holdings_count=count or 0
    )


def list_snapshots(session: Session, user_id: str) -> list[Snapshot]:
    """Newest statement first: by the statement's own date, upload order as tie-break."""
    return list(session.scalars(
        select(Snapshot).where(Snapshot.user_id == user_id)
        .order_by(Snapshot.as_of_date.desc().nulls_last(), Snapshot.id.desc())
    ))


def get_portfolio(session: Session, user_id: str, snapshot_id: int | None = None) -> PortfolioOut | None:
    snaps = list_snapshots(session, user_id)
    if not snaps:
        return None
    snap = next((s for s in snaps if s.id == snapshot_id), None) if snapshot_id else snaps[0]
    if snap is None:
        return None

    rows = list(session.scalars(select(Holding).where(Holding.snapshot_id == snap.id)))
    securities = {
        s.isin: s for s in session.scalars(select(Security).where(Security.isin.in_([h.isin for h in rows])))
    }
    notes = {
        n.isin: n.note for n in session.scalars(
            select(HoldingNote).where(HoldingNote.user_id == user_id, HoldingNote.isin.in_([h.isin for h in rows]))
        )
    }

    total_value = sum(h.closing_value for h in rows)
    total_cost = sum(h.buy_value for h in rows)
    total_pnl = sum(h.unrealised_pnl for h in rows)

    holdings = []
    by_sector: dict[str, list[Holding]] = defaultdict(list)
    for h in sorted(rows, key=lambda h: -h.closing_value):
        sec = securities.get(h.isin)
        sector = sec.canonical_sector if sec else "Unmapped"
        by_sector[sector].append(h)
        holdings.append(HoldingOut(
            isin=h.isin, name=h.name, sector=sector,
            sector_source=sec.sector_source if sec else "llm",
            quantity=h.quantity, avg_buy_price=h.avg_buy_price, closing_price=h.closing_price,
            buy_value=h.buy_value, closing_value=h.closing_value, unrealised_pnl=h.unrealised_pnl,
            pnl_pct=_pct(h.unrealised_pnl, h.buy_value),
            weight_pct=_pct(h.closing_value, total_value),
            note=notes.get(h.isin, ""),
        ))

    sectors = sorted(
        (SectorWeight(
            sector=name, value=sum(h.closing_value for h in hs),
            weight_pct=_pct(sum(h.closing_value for h in hs), total_value),
            pnl=sum(h.unrealised_pnl for h in hs), holdings_count=len(hs),
        ) for name, hs in by_sector.items()),
        key=lambda s: -s.value,
    )

    return PortfolioOut(
        snapshot=snapshot_out(session, snap),
        totals=Totals(
            invested=total_cost, current_value=total_value, unrealised_pnl=total_pnl,
            pnl_pct=_pct(total_pnl, total_cost), holdings_count=len(rows),
            losers_count=sum(1 for h in rows if h.unrealised_pnl < 0),
        ),
        holdings=holdings,
        sectors=sectors,
    )
