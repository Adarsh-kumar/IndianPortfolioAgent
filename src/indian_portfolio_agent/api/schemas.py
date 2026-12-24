from __future__ import annotations

from datetime import date, datetime
from typing import Any, Literal

from pydantic import BaseModel, Field


class SnapshotOut(BaseModel):
    id: int
    as_of_date: date | None
    uploaded_at: datetime
    holdings_count: int


class UploadResult(BaseModel):
    snapshot: SnapshotOut
    duplicate: bool = Field(description="True when this exact file was uploaded before.")
    warnings: list[str] = []
    unmapped_isins: list[str] = Field(
        default=[], description="Holdings whose sector could not be determined; set them by hand."
    )


class HoldingOut(BaseModel):
    isin: str
    name: str
    sector: str
    sector_source: str
    quantity: float
    avg_buy_price: float
    closing_price: float
    buy_value: float
    closing_value: float
    unrealised_pnl: float
    pnl_pct: float
    weight_pct: float
    note: str


class SectorWeight(BaseModel):
    sector: str
    value: float
    weight_pct: float
    pnl: float
    holdings_count: int


class Totals(BaseModel):
    invested: float
    current_value: float
    unrealised_pnl: float
    pnl_pct: float
    holdings_count: int
    losers_count: int


class PortfolioOut(BaseModel):
    snapshot: SnapshotOut
    totals: Totals
    holdings: list[HoldingOut]
    sectors: list[SectorWeight]


class NoteIn(BaseModel):
    note: str = Field(max_length=20_000)


class SectorIn(BaseModel):
    sector: str


class SectorsOut(BaseModel):
    sectors: list[str]


SleeveName = Literal["core", "policy", "option", "ballast"]


class SleeveIn(BaseModel):
    sleeve: Literal["core", "policy", "option", "ballast", "auto"] = Field(
        description="'auto' removes a manual choice and returns to the derived sleeve."
    )


class RebalanceIn(BaseModel):
    risk_band: Literal["low", "medium", "high"] = "medium"
    external_values: dict[SleeveName, float] = Field(
        default={},
        description="Rupee value held outside this statement, by sleeve (e.g. FDs and debt funds as "
        "'ballast'). Targets cover the whole portfolio, so leave this out and ballast looks empty.",
    )


class SleeveRow(BaseModel):
    sleeve: str
    target_pct: float | None = Field(description="None for 'unassigned', which has no target.")
    actual_pct: float
    drift_pp: float | None
    value: float
    gap_value: float | None = Field(description="Rupees to add (+) or remove (-) to reach target.")
    breached: bool = Field(description="Outside the 5/25 band.")
    action: str = Field(description="add | trim | hold | classify")


class PositionAssignment(BaseModel):
    isin: str
    name: str
    sector: str
    sleeve: str
    sleeve_source: str = Field(description="'manual' or 'derived'")
    weight_pct: float


class PositionFlag(BaseModel):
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


class SectorShare(BaseModel):
    sector: str
    share_pct: float
    over_limit: bool


class Concentration(BaseModel):
    """Measured over direct stocks only; a fund is already diversified."""

    holdings_count: int
    effective_holdings: float
    effective_sectors: float
    top3_share_pct: float
    unmapped_pct: float
    sector_shares: list[SectorShare]


class RebalanceOut(BaseModel):
    snapshot: SnapshotOut
    risk_band: str
    total_value: float
    sleeves: list[SleeveRow]
    positions: list[PositionAssignment]
    position_flags: list[PositionFlag]
    concentration: Concentration
    actions: list[str]
    notes: list[str]


GrowthSleeveName = Literal["core", "compounders", "policy_cyclical", "contra_early", "ballast"]


class ProfileIn(BaseModel):
    risk_band: Literal["low", "medium", "high"] = "medium"
    external_values: dict[GrowthSleeveName, float] = Field(default_factory=dict)
    min_analysis_inr: float = Field(default=50_000.0, ge=0)
    target_max_active_holdings: int = Field(default=30, ge=5, le=100)


class ProfileOut(BaseModel):
    risk_band: Literal["low", "medium", "high"]
    external_values: dict[str, float]
    min_analysis_inr: float
    target_max_active_holdings: int


class WatchlistIn(BaseModel):
    isin: str = Field(min_length=2, max_length=16)
    name: str = Field(min_length=1, max_length=200)
    sector: str = "Unmapped"
    target_sleeve: Literal["compounders", "policy_cyclical", "contra_early"] = "compounders"
    note: str = Field(default="", max_length=2000)


class WatchlistOut(BaseModel):
    isin: str
    name: str
    sector: str
    target_sleeve: str
    note: str
    created_at: datetime


class MacroIndicatorOut(BaseModel):
    series_id: str
    label: str
    market: str
    value: float
    unit: str
    as_of: str
    provenance: str
    source_ref: str


class GlobalMacroOut(BaseModel):
    as_of_date: str
    in_us_10y_spread_bps: float | None
    rates_carry_regime: str
    liquidity_flow_regime: str
    domestic_growth_credit: str
    china_supply_commodity: str
    alerts: list[str]
    provenance_counts: dict[str, int]
    indicators: list[MacroIndicatorOut]
    india_policy_notes: list[str]
    us_policy_notes: list[str]
    china_policy_notes: list[str]


class GrowthSleeveOut(BaseModel):
    sleeve: str
    target_pct: float | None
    actual_pct: float
    drift_pp: float | None
    value: float
    gap_value: float | None
    breached: bool
    action: str


class GrowthPositionFlagOut(BaseModel):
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


class LoserTriageOut(BaseModel):
    isin: str
    name: str
    sector: str
    sleeve: str
    weight_pct: float
    unrealised_pnl_pct: float
    unrealised_pnl: float
    reasons: list[str]


class FactorClusterOut(BaseModel):
    cluster: str
    value: float
    share_pct: float
    over_limit: bool
    holdings_count: int


class DeploymentIdeaOut(BaseModel):
    isin: str
    name: str
    sector: str
    target_sleeve: str
    source: str
    current_weight_pct: float
    max_cap_pct: float
    headroom_value: float
    priority_score: float
    rationale: str


class GrowthAlignmentSchema(BaseModel):
    risk_band: str
    total_value: float
    active_direct_count: int
    sprawl_over_limit: bool
    contra_ceiling_breached: bool
    contra_actual_pct: float
    sleeves: list[GrowthSleeveOut]
    tracking_holdings: list[str]
    tail_holdings: list[str]
    position_flags: list[GrowthPositionFlagOut]
    loser_triage: list[LoserTriageOut]
    factor_clusters: list[FactorClusterOut]
    deployment_ideas: list[DeploymentIdeaOut]
    effective_holdings: float
    effective_sectors: float
    actions: list[str]


class AnalysePortfolioIn(BaseModel):
    risk_band: Literal["low", "medium", "high"] | None = None
    external_values: dict[GrowthSleeveName, float] | None = None
    min_analysis_inr: float | None = Field(default=None, ge=0)
    force_refresh: bool = False
    allow_web: bool = True
    run_sector_analysis: bool = True
    run_company_analysis: bool = True


class PortfolioAnalysisOut(BaseModel):
    run_id: str | None
    artifact_path: str | None
    snapshot: SnapshotOut
    macro: GlobalMacroOut
    alignment: GrowthAlignmentSchema
    company_scorecards: dict[str, dict[str, Any]]
    sector_views: dict[str, dict[str, Any]]


class GroundingImportResult(BaseModel):
    imported_count: int
    kind: str


class DiagnoseHoldingIn(BaseModel):
    isin: str = Field(min_length=2, max_length=20)
    name: str = Field(default="", max_length=200)
    quantity: float = Field(default=0.0, ge=0)
    buy_value: float = Field(default=0.0, ge=0)
    current_value: float = Field(ge=0)
    sector: str | None = None
    manual_sleeve: str | None = None


class DiagnoseRequest(BaseModel):
    risk_band: Literal["low", "medium", "high", "conservative", "balanced", "aggressive"] = "medium"
    min_analysis_inr: float = Field(default=50_000.0, ge=0)
    target_max_active_holdings: int = Field(default=30, ge=5, le=100)
    holdings: list[DiagnoseHoldingIn] = Field(min_length=1)
    external_assets: dict[GrowthSleeveName, float] = Field(default_factory=dict)


class DiagnoseMetadataOut(BaseModel):
    snapshot_version: str
    ruleset_version: str
    scored_coverage_pct: float
    unscored_tail_count: int
    unscored_tail_value: float
    quarantined_count: int
    latency_ms: float
    sebi_disclosure: str


class DiagnosticSubScoreOut(BaseModel):
    dimension: str
    score: float
    weight_pct: float
    summary: str


class DiagnosticRiskOut(BaseModel):
    severity: str
    code: str
    title: str
    detail: str
    affected_value: float
    affected_pct: float


class PortfolioHealthOut(BaseModel):
    composite_score: float
    sub_scores: list[DiagnosticSubScoreOut]
    total_value: float
    active_direct_count: int
    sprawl_over_limit: bool
    contra_ceiling_breached: bool
    contra_actual_pct: float
    effective_holdings: float
    effective_sectors: float
    sleeves: list[GrowthSleeveOut]
    factor_clusters: list[FactorClusterOut]
    position_flags: list[GrowthPositionFlagOut]
    loser_triage: list[LoserTriageOut]
    tracking_holdings: list[str]
    tail_holdings: list[str]
    top_risks: list[DiagnosticRiskOut]


class DiagnoseHoldingOut(BaseModel):
    isin: str
    name: str
    status: Literal["scored", "unscored_tail", "quarantined", "fund", "tracking"]
    sector: str
    sub_sector: str = ""
    value_chain_role: str = ""
    archetype: str | None = None
    sleeve: str
    weight_pct: float
    current_value: float
    buy_value: float
    pnl_pct: float
    company_stage: int | None = None
    learning_score: float | None = None
    cap_pct: float | None = None
    sub_sector_verdict: str | None = None
    trend_regime: str | None = None
    trend_score: float | None = None
    dma_state: str | None = None
    divergence_signal: str | None = None
    trend_patterns: list[str] = Field(default_factory=list)
    flags: list[str] = Field(default_factory=list)
    macro_clusters: list[str] = Field(default_factory=list)
    financial_ratios: dict[str, float] = Field(default_factory=dict)
    policy_risk_impacts: list[dict[str, str]] = Field(default_factory=list)
    evidence_summary: dict[str, Any] = Field(default_factory=dict)


class DiagnoseResponse(BaseModel):
    metadata: DiagnoseMetadataOut
    macro_regime: GlobalMacroOut
    portfolio_health: PortfolioHealthOut
    holdings: list[DiagnoseHoldingOut]


class SnapshotStatusOut(BaseModel):
    snapshot_version: str
    ruleset_version: str
    macro_as_of_date: str
    companies_count: int
    sectors_count: int
    quarantined_isins: list[str]


class SingleStockVerifyIn(BaseModel):
    force_refresh: bool = True


class SingleStockDossierOut(BaseModel):
    isin: str
    symbol: str = ""
    name: str
    status: Literal["scored", "unscored_tail", "quarantined"]
    snapshot_version: str
    ruleset_version: str
    sector: str
    sub_sector: str = ""
    value_chain_role: str = ""
    archetype: str = ""
    data_mix: str = "indexed"
    enrichment_tier: str = "financial_only"
    as_of_date: str = ""
    qualitative_verified_at: str = ""
    company_stage: int | None = None
    learning_score: float | None = None
    company_cap_pct: float | None = None
    broken_link_flags: list[str] = Field(default_factory=list)
    macro_clusters: list[str] = Field(default_factory=list)
    dimensions: dict[str, Any] = Field(default_factory=dict)
    financial_ratios: dict[str, float] = Field(default_factory=dict)
    execution_trend: dict[str, Any] = Field(default_factory=dict)
    policy_promise_checks: list[dict[str, str]] = Field(default_factory=list)
    bound_policy_claims: list[dict[str, Any]] = Field(default_factory=list)
    web_citations: list[dict[str, str]] = Field(default_factory=list)
    summary: str = ""
    sector_view: dict[str, Any] | None = None
    sub_sector_execution: dict[str, Any] | None = None
    risk_transmission: dict[str, Any] = Field(default_factory=dict)
    macro_assessment: dict[str, Any] = Field(default_factory=dict)
    sebi_disclosure: str
