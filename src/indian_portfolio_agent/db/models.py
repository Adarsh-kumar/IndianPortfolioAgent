"""
Storage model for the portfolio app.

Every per-user table carries ``user_id`` from the start. The app is single-user
today (``DEFAULT_USER_ID``), but making it multi-tenant later is then an auth
change and a Postgres switch, not a schema rewrite.

``securities`` is shared across users: a company's sector is a fact about the
company, so it is classified once and reused.
"""
from __future__ import annotations

from datetime import UTC, date, datetime

from sqlalchemy import Date, DateTime, Float, ForeignKey, Index, Integer, String, Text, UniqueConstraint
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

DEFAULT_USER_ID = "local"


def _now() -> datetime:
    return datetime.now(UTC)


class Base(DeclarativeBase):
    pass


class Security(Base):
    __tablename__ = "securities"

    isin: Mapped[str] = mapped_column(String(12), primary_key=True)
    name: Mapped[str] = mapped_column(String(200))
    canonical_sector: Mapped[str] = mapped_column(String(64), default="Unmapped")
    # "llm" = model-classified, "manual" = user override (never overwritten by a re-classify).
    sector_source: Mapped[str] = mapped_column(String(16), default="llm")
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now, onupdate=_now)


class Snapshot(Base):
    """One uploaded statement. Kept (not overwritten) so uploads can be compared over time."""

    __tablename__ = "snapshots"
    __table_args__ = (
        # Re-uploading the same file is a no-op rather than a duplicate snapshot.
        UniqueConstraint("user_id", "file_sha256", name="uq_snapshot_user_file"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    user_id: Mapped[str] = mapped_column(String(64), index=True, default=DEFAULT_USER_ID)
    source: Mapped[str] = mapped_column(String(32), default="groww_xlsx")
    file_sha256: Mapped[str] = mapped_column(String(64))
    as_of_date: Mapped[date | None] = mapped_column(Date, nullable=True)
    uploaded_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)

    holdings: Mapped[list[Holding]] = relationship(
        back_populates="snapshot", cascade="all, delete-orphan"
    )


class Holding(Base):
    __tablename__ = "holdings"
    __table_args__ = (
        UniqueConstraint("snapshot_id", "isin", name="uq_holding_snapshot_isin"),
        Index("ix_holdings_user_isin", "user_id", "isin"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    snapshot_id: Mapped[int] = mapped_column(ForeignKey("snapshots.id", ondelete="CASCADE"))
    user_id: Mapped[str] = mapped_column(String(64), default=DEFAULT_USER_ID)
    isin: Mapped[str] = mapped_column(String(12))
    name: Mapped[str] = mapped_column(String(200))
    quantity: Mapped[float] = mapped_column(Float)
    avg_buy_price: Mapped[float] = mapped_column(Float)
    buy_value: Mapped[float] = mapped_column(Float)
    closing_price: Mapped[float] = mapped_column(Float)
    closing_value: Mapped[float] = mapped_column(Float)
    unrealised_pnl: Mapped[float] = mapped_column(Float)

    snapshot: Mapped[Snapshot] = relationship(back_populates="holdings")


class HoldingNote(Base):
    """User notes per stock. Keyed by ISIN, not snapshot, so they survive new uploads."""

    __tablename__ = "holding_notes"

    user_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    isin: Mapped[str] = mapped_column(String(12), primary_key=True)
    note: Mapped[str] = mapped_column(Text, default="")
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now, onupdate=_now)


class HoldingSleeve(Base):
    """A manual sleeve choice per stock. Keyed by ISIN, not snapshot, so it survives new uploads.

    No row means "use the derived sleeve" (see portfolio/sleeves.py).
    """

    __tablename__ = "holding_sleeves"

    user_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    isin: Mapped[str] = mapped_column(String(12), primary_key=True)
    sleeve: Mapped[str] = mapped_column(String(16))
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now, onupdate=_now)


class PortfolioProfile(Base):
    """Persisted investor strategy settings (risk band, external values, floors)."""

    __tablename__ = "portfolio_profiles"

    user_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    risk_band: Mapped[str] = mapped_column(String(16), default="medium")
    external_values_json: Mapped[str] = mapped_column(Text, default="{}")
    min_analysis_inr: Mapped[float] = mapped_column(Float, default=50_000.0)
    target_max_active_holdings: Mapped[int] = mapped_column(Integer, default=30)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now, onupdate=_now)


class WatchlistItem(Base):
    """Prospective buy candidates evaluated alongside held positions."""

    __tablename__ = "watchlist_items"
    __table_args__ = (
        UniqueConstraint("user_id", "isin", name="uq_watchlist_user_isin"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    user_id: Mapped[str] = mapped_column(String(64), index=True, default=DEFAULT_USER_ID)
    isin: Mapped[str] = mapped_column(String(16))
    name: Mapped[str] = mapped_column(String(200))
    canonical_sector: Mapped[str] = mapped_column(String(64), default="Unmapped")
    target_sleeve: Mapped[str] = mapped_column(String(32), default="compounders")
    note: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)


class ResearchCache(Base):
    """Cached macro, sector, or company research payloads with TTL and provenance."""

    __tablename__ = "research_cache"

    cache_key: Mapped[str] = mapped_column(String(128), primary_key=True)
    kind: Mapped[str] = mapped_column(String(16), index=True)  # macro | sector | company
    provenance: Mapped[str] = mapped_column(String(16), default="web")
    payload_json: Mapped[str] = mapped_column(Text)
    fetched_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)


class CompanyMetric(Base):
    """Latest grounded company financial & execution metrics snapshot."""

    __tablename__ = "company_metrics"

    isin: Mapped[str] = mapped_column(String(16), primary_key=True)
    name: Mapped[str] = mapped_column(String(200))
    source: Mapped[str] = mapped_column(String(32), default="csv_import")
    as_of_date: Mapped[str] = mapped_column(String(32), default="")
    metrics_json: Mapped[str] = mapped_column(Text)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now, onupdate=_now)


class CompanyMetricHistory(Base):
    """Multi-period quarterly, annual, and price-DMA history for pattern mining & backtests."""

    __tablename__ = "company_metric_history"
    __table_args__ = (
        UniqueConstraint("isin", "period_type", "period_end", name="uq_company_hist_isin_type_date"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    isin: Mapped[str] = mapped_column(String(16), index=True)
    period_type: Mapped[str] = mapped_column(String(16))  # quarterly | annual | technical
    period_end: Mapped[str] = mapped_column(String(32), index=True)  # YYYY-MM-DD
    published_at: Mapped[str] = mapped_column(String(32), default="")  # look-ahead-safe date
    source: Mapped[str] = mapped_column(String(32), default="yfinance_pilot")
    metrics_json: Mapped[str] = mapped_column(Text)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now, onupdate=_now)


class MacroIndicator(Base):
    """Quantitative IN / US / China macro time-series observations."""

    __tablename__ = "macro_indicators"
    __table_args__ = (
        UniqueConstraint("series_id", "market", "obs_date", name="uq_macro_series_market_date"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    series_id: Mapped[str] = mapped_column(String(64), index=True)
    market: Mapped[str] = mapped_column(String(16), default="IN")  # IN | US | CHINA | GLOBAL
    obs_date: Mapped[str] = mapped_column(String(32))
    published_at: Mapped[str] = mapped_column(String(32), default="")
    value: Mapped[float] = mapped_column(Float)
    unit: Mapped[str] = mapped_column(String(32), default="")
    source: Mapped[str] = mapped_column(String(64), default="csv_import")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)


class CompanyQualitative(Base):
    """Verified qualitative moat, qualification/repeatability & policy-promise ledger per ISIN."""

    __tablename__ = "company_qualitative"

    isin: Mapped[str] = mapped_column(String(16), primary_key=True)
    name: Mapped[str] = mapped_column(String(200), default="")
    sector: Mapped[str] = mapped_column(String(64), default="Unmapped")
    sub_sector: Mapped[str] = mapped_column(String(64), default="")
    value_chain_role: Mapped[str] = mapped_column(String(32), default="")
    qualification_score: Mapped[int | None] = mapped_column(Integer, nullable=True)
    qualification_evidence: Mapped[str] = mapped_column(Text, default="")
    repeatability_score: Mapped[int | None] = mapped_column(Integer, nullable=True)
    repeatability_evidence: Mapped[str] = mapped_column(Text, default="")
    order_book_to_bill: Mapped[float | None] = mapped_column(Float, nullable=True)
    policy_promise_checks_json: Mapped[str] = mapped_column(Text, default="[]")
    bound_policy_claims_json: Mapped[str] = mapped_column(Text, default="[]")
    targeted_queries_json: Mapped[str] = mapped_column(Text, default="[]")
    web_citations_json: Mapped[str] = mapped_column(Text, default="[]")
    summary: Mapped[str] = mapped_column(Text, default="")
    payload_json: Mapped[str] = mapped_column(Text, default="{}")
    provenance: Mapped[str] = mapped_column(String(16), default="web")
    verified_at: Mapped[str] = mapped_column(String(32), default="")
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now, onupdate=_now)
