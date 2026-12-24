"""
Sub-sector and company-level policy binding for targeted verification.
Pure Python, zero DB/web imports.

Binds a specific company's ``(canonical_sector, sub_sector, value_chain_role)``
to active ``PolicyClaim`` records, ``HousePolicyThesis``, and sub-sector
walk-vs-talk KPIs so web research verifies specific macro/policy promises
rather than firing generic sector templates.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from indian_portfolio_agent.analysis.policy_claims import (
    HousePolicyThesis,
    PolicyClaim,
    active_claims_as_of,
    compute_claim_weight,
)

# Metrics evaluated across growth, cash, leverage, margins, capex & valuation.
CORE_METRIC_KEYS: tuple[str, ...] = (
    "rev_growth_yoy_pct",
    "ebitda_growth_yoy_pct",
    "pat_growth_yoy_pct",
    "roce_pct",
    "roe_pct",
    "ebitda_margin_pct",
    "debt_to_equity",
    "net_debt_to_ebitda",
    "interest_coverage",
    "cfo_inr_cr",
    "ebitda_inr_cr",
    "fcf_inr_cr",
    "capex_to_revenue_pct",
    "capex_to_cfo_ratio",
    "wc_days",
    "ltm_ev_ebitda",
    "pe_ratio",
    "peg_ratio",
    "order_book_to_bill",
)


@dataclass(frozen=True)
class SubSectorLens:
    """Walk-vs-talk verification lens for a granular ``sub_sector``."""

    sub_sector: str
    label: str
    default_clusters: tuple[str, ...]
    verification_focus: tuple[str, ...]
    falsification_risks: tuple[str, ...]
    query_templates: tuple[str, ...] = ()


@dataclass(frozen=True)
class SectorQueryTuning:
    """Analyst-tunable sector query templates and extra research checkpoints."""

    sector: str
    extra_focus: tuple[str, ...] = ()
    query_templates: tuple[str, ...] = ()


@dataclass(frozen=True)
class CompanyQueryTuning:
    """Analyst-tunable overrides & pinned queries for a single company (ISIN or symbol)."""

    key: str
    name: str = ""
    sub_sector: str = ""
    value_chain_role: str = ""
    verification_focus: tuple[str, ...] = ()
    falsification_risks: tuple[str, ...] = ()
    custom_queries: tuple[str, ...] = ()


@dataclass(frozen=True)
class AnalystQueryConfig:
    """Container loaded from ``data/analyst_query_config.yaml``."""

    sectors: dict[str, SectorQueryTuning]
    sub_sectors: dict[str, SubSectorLens]
    companies: dict[str, CompanyQueryTuning]

    @classmethod
    def empty(cls) -> AnalystQueryConfig:
        return cls(sectors={}, sub_sectors={}, companies={})


def _str_tuple(raw: Any) -> tuple[str, ...]:
    if not raw or not isinstance(raw, list | tuple):
        return ()
    return tuple(str(x).strip() for x in raw if str(x).strip())


def load_analyst_query_config(path: Path | None) -> AnalystQueryConfig:
    """Load analyst-tunable sector, sub-sector, and company query overrides."""
    if path is None or not path.is_file():
        return AnalystQueryConfig.empty()
    import yaml

    parsed = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(parsed, dict):
        return AnalystQueryConfig.empty()

    sec_map: dict[str, SectorQueryTuning] = {}
    for sec_name, block in (parsed.get("sectors") or {}).items():
        if not isinstance(block, dict):
            continue
        sec_key = str(sec_name).strip()
        sec_map[sec_key] = SectorQueryTuning(
            sector=sec_key,
            extra_focus=_str_tuple(block.get("extra_focus")),
            query_templates=_str_tuple(block.get("query_templates")),
        )

    sub_map: dict[str, SubSectorLens] = {}
    for sub_id, block in (parsed.get("sub_sectors") or {}).items():
        if not isinstance(block, dict):
            continue
        key = str(sub_id).strip()
        base = SUB_SECTOR_VERIFICATION_LENSES.get(key)
        sub_map[key] = SubSectorLens(
            sub_sector=key,
            label=str(block.get("label") or (base.label if base else key)).strip(),
            default_clusters=_str_tuple(block.get("default_clusters")) or (base.default_clusters if base else ()),
            verification_focus=_str_tuple(block.get("verification_focus")) or (base.verification_focus if base else ()),
            falsification_risks=_str_tuple(block.get("falsification_risks")) or (base.falsification_risks if base else ()),
            query_templates=_str_tuple(block.get("query_templates")),
        )

    comp_map: dict[str, CompanyQueryTuning] = {}
    for raw_key, block in (parsed.get("companies") or {}).items():
        if not isinstance(block, dict):
            continue
        ckey = str(raw_key).strip().upper()
        comp_map[ckey] = CompanyQueryTuning(
            key=ckey,
            name=str(block.get("name") or "").strip(),
            sub_sector=str(block.get("sub_sector") or "").strip(),
            value_chain_role=str(block.get("value_chain_role") or "").strip().lower(),
            verification_focus=_str_tuple(block.get("verification_focus")),
            falsification_risks=_str_tuple(block.get("falsification_risks")),
            custom_queries=_str_tuple(block.get("custom_queries")),
        )

    return AnalystQueryConfig(sectors=sec_map, sub_sectors=sub_map, companies=comp_map)


class _SafeDict(dict):
    def __missing__(self, key: str) -> str:
        return ""


def render_query_template(template: str, **kwargs: str) -> str:
    """Safely substitute placeholders and collapse extra whitespace."""
    rendered = template.format_map(_SafeDict({k: str(v or "") for k, v in kwargs.items()}))
    return " ".join(rendered.split()).strip()


SUB_SECTOR_VERIFICATION_LENSES: dict[str, SubSectorLens] = {
    "specialty_chemicals": SubSectorLens(
        sub_sector="specialty_chemicals",
        label="Specialty Chemicals & Intermediates",
        default_clusters=("china_supply", "us_export"),
        verification_focus=(
            "Capacity utilisation % and debottlenecking / Zone-IV / MPP commercialisation timelines",
            "Spreads and realisations post-Chinese dumping / anti-dumping duty (ADD) or QCOs",
            "Contract / CRAMS / take-or-pay revenue mix shift vs commodity molecules",
        ),
        falsification_risks=(
            "CWIP commissioning delays or <1.0x fixed-asset turnover after plant ramp",
            "Chinese PPI deflation compressing margins despite volume recovery",
        ),
    ),
    "cdmo_api_pharma": SubSectorLens(
        sub_sector="cdmo_api_pharma",
        label="CDMO / CRAMS / Complex APIs",
        default_clusters=("us_export", "china_supply", "regulatory_sensitive"),
        verification_focus=(
            "USFDA / EMA / PMDA inspection clearances and innovator clinical-to-commercial phase-III molecules",
            "Capacity block utilization, repeat innovator MSA extensions, and peptide/biologics pipeline wins",
            "CFO/EBITDA conversion vs working-capital debtor days during customer destocking",
        ),
        falsification_risks=(
            "Customer concentration / Biosecure rhetoric without actual RFPs converting to revenue",
            "Repeated capex without margin or ROCE expansion (value-trap gestation)",
        ),
    ),
    "pharma_formulations": SubSectorLens(
        sub_sector="pharma_formulations",
        label="Branded & Export Formulations",
        default_clusters=("us_export", "regulatory_sensitive", "domestic_consumption"),
        verification_focus=(
            "India chronic therapy growth vs US generic price erosion / NLEM price caps",
            "USFDA OAI/WL plant remediation status and specialty/gRevlimid transition replacements",
        ),
        falsification_risks=(
            "One-off exclusivity cliff without replacement complex launches",
        ),
    ),
    "defence_aerospace": SubSectorLens(
        sub_sector="defence_aerospace",
        label="Defence Electronics, Shipbuilding & Aerospace Precision",
        default_clusters=("govt_capex", "us_export"),
        verification_focus=(
            "DAC AoN / MoD contract conversions into funded executable order book (order-book-to-bill)",
            "Indigenous subsystem certification / qualification milestones and delivery schedule",
            "Milestone payment receipts and receivable days with Defence PSUs / MoD / global OEMs",
        ),
        falsification_risks=(
            "High EV/EBITDA pricing years of future AoN conversion without quarterly billing traction",
        ),
    ),
    "capital_goods_grid_power": SubSectorLens(
        sub_sector="capital_goods_grid_power",
        label="Power T&D Grid Equipment, Smart Meters & Renewables CapGoods",
        default_clusters=("govt_capex", "rate_credit"),
        verification_focus=(
            "PowerGrid / RDSS / HVDC & transformer order inflow YoY and executable backlog",
            "Execution bottleneck relief (CRGO steel/bushing supply) and working-capital receivable cycle",
        ),
        falsification_risks=(
            "Smart-meter / EPC billing delays inflating debtor days and choking CFO",
        ),
    ),
    "electronics_ems": SubSectorLens(
        sub_sector="electronics_ems",
        label="Electronics Manufacturing Services (EMS) & Components",
        default_clusters=("govt_capex", "china_supply", "us_export"),
        verification_focus=(
            "PLI disbursement / non-mobile industrial, auto & railway PCB mix diversification",
            "Gross margin durability as assembly shifts toward higher-value PCBA/box-build",
        ),
        falsification_risks=(
            "Low-margin assembly dependency with rising inventory/WC stretch",
        ),
    ),
    "industrial_precision_mfg": SubSectorLens(
        sub_sector="industrial_precision_mfg",
        label="Precision Engineering, Tubes & Industrial Machinery",
        default_clusters=("govt_capex", "us_export"),
        verification_focus=(
            "Export qualification repeats in energy/auto/industrials and domestic capex order momentum",
            "ROCE resilience and pricing power over steel/nickel/alloy raw-material swings",
        ),
        falsification_risks=(
            "Cyclical industrial slowdown or export tariff shock hurting utilisation",
        ),
    ),
    "exchanges_wealth_amc": SubSectorLens(
        sub_sector="exchanges_wealth_amc",
        label="Exchanges, Depositories, AMCs & Wealth Platforms",
        default_clusters=("regulatory_sensitive", "domestic_consumption"),
        verification_focus=(
            "SEBI derivatives lot-size / weekly-expiry impact on options ADTO vs cash/MF/commodity mix",
            "Monthly SIP inflows, retail demat/folia additions, and operating leverage",
        ),
        falsification_risks=(
            "Regulatory fee/turnover curbs hitting concentrated derivatives revenue pools",
        ),
    ),
    "housing_finance": SubSectorLens(
        sub_sector="housing_finance",
        label="Affordable & Prime Housing Finance",
        default_clusters=("rate_credit", "domestic_consumption"),
        verification_focus=(
            "AUM growth, spread / NIM trajectory across RBI repo-rate cycle, and CoF transmission",
            "GNPA / 1+ DPD asset-quality stability across self-employed & affordable cohorts",
        ),
        falsification_risks=(
            "BT-out attrition or yield compression squeezing RoA",
        ),
    ),
    "nbfc_credit": SubSectorLens(
        sub_sector="nbfc_credit",
        label="NBFCs, Vehicle, Gold & Consumer Finance",
        default_clusters=("rate_credit", "regulatory_sensitive", "domestic_consumption"),
        verification_focus=(
            "RBI risk-weight / MFI / unsecured guardrails effect on disbursement growth & CoF",
            "Credit cost bps, GNPA/Stage-3 stability, and RoA resilience",
        ),
        falsification_risks=(
            "Unsecured / MFI slippage spike or funding cost squeeze",
        ),
    ),
    "banks": SubSectorLens(
        sub_sector="banks",
        label="Commercial & Small Finance Banks",
        default_clusters=("rate_credit", "domestic_consumption"),
        verification_focus=(
            "Deposit / CASA growth vs system CD-ratio limits, NIM compression vs repo easing",
            "Slippage ratio & credit cost normalization",
        ),
        falsification_risks=(
            "Deposit mobilization bottlenecks capping loan growth or MFI/unsecured slippages",
        ),
    ),
    "apparel_textile_exporters": SubSectorLens(
        sub_sector="apparel_textile_exporters",
        label="Apparel & Home-Textile Exporters",
        default_clusters=("us_export", "china_supply"),
        verification_focus=(
            "US/UK/EU tariff/FTA shifts, Bangladesh/China-plus-one customer wallet share gains",
            "Capacity ramp in nearshore facilities and EBITDA margin recovery",
        ),
        falsification_risks=(
            "US apparel demand slowdown or reciprocal tariff barriers",
        ),
    ),
    "water_treatment_epc": SubSectorLens(
        sub_sector="water_treatment_epc",
        label="Water Desalination, Reuse & Municipal/Industrial EPC",
        default_clusters=("govt_capex",),
        verification_focus=(
            "EP & O&M annuity mix share, net cash position, and municipal receivable discipline",
            "New desalination / industrial ZLD / green-hydrogen water contract wins",
        ),
        falsification_risks=(
            "State/municipal payment delays turning profit into uncollected receivables",
        ),
    ),
    "consumer_internet_platforms": SubSectorLens(
        sub_sector="consumer_internet_platforms",
        label="Digital Consumer & Quick-Commerce Platforms",
        default_clusters=("domestic_consumption", "regulatory_sensitive"),
        verification_focus=(
            "GOV/MTU growth vs contribution-margin / adjusted-EBITDA breakeven stability",
            "Dark-store / fulfilment unit economics and competitive take-rate pressure",
        ),
        falsification_risks=(
            "Discounting wars eroding contribution margins or gig/platform regulatory costs",
        ),
    ),
    "it_services_erd": SubSectorLens(
        sub_sector="it_services_erd",
        label="IT Services & ER&D",
        default_clusters=("us_export",),
        verification_focus=(
            "US BFSI/manufacturing discretionary deal TCV conversions & AI productivity pricing impact",
            "EBIT margin defence and constant-currency revenue acceleration",
        ),
        falsification_risks=(
            "Prolonged US macro uncertainty stalling deal ramp-ups",
        ),
    ),
}

_FALLBACK_LENS = SubSectorLens(
    sub_sector="general_equity",
    label="Listed Indian Equity",
    default_clusters=("domestic_consumption",),
    verification_focus=(
        "Quarterly revenue/EBITDA trajectory, CFO/EBITDA cash conversion, and ROCE trend",
        "Demand catalysts and regulatory/input-cost pressures specific to the company",
    ),
    falsification_risks=(
        "Growth disconnected from cash generation or stretched working capital",
    ),
)


@dataclass(frozen=True)
class CompanyPolicyContext:
    """Niche policy + sub-sector verification context bound to one company."""

    isin: str
    name: str
    canonical_sector: str
    sub_sector: str
    sub_sector_label: str
    value_chain_role: str
    archetype: str
    as_of_date: str
    house_thesis_summary: str
    bound_claims: tuple[PolicyClaim, ...]
    verification_focus: tuple[str, ...]
    falsification_risks: tuple[str, ...]
    macro_clusters: tuple[str, ...]
    indexed_metrics_summary: dict[str, Any]
    missing_metric_keys: tuple[str, ...]
    custom_queries: tuple[str, ...] = ()
    sub_sector_queries: tuple[str, ...] = ()
    quant_pulse_summary: str = ""
    survey_sentiment_summary: str = ""
    execution_trend_summary: str = ""


def _claims_for_company(
    sector: str,
    value_chain_role: str,
    claims: Iterable[PolicyClaim],
    as_of_date: str,
    preferred_clusters: tuple[str, ...],
) -> tuple[PolicyClaim, ...]:
    active = active_claims_as_of(claims, as_of_date)
    role = (value_chain_role or "all").strip().lower()
    cluster_set = set(preferred_clusters)

    scored: list[tuple[float, PolicyClaim]] = []
    for c in active:
        sector_match = c.sector == sector
        role_match = c.value_chain_role in {"all", role}
        cluster_overlap = bool(cluster_set.intersection(c.affected_clusters))
        if sector_match and role_match:
            prio = 2.0 + compute_claim_weight(c, as_of_date)
            if c.value_chain_role == role and role != "all":
                prio += 0.5
            scored.append((prio, c))
        elif (not sector_match) and role_match and cluster_overlap and c.commitment_stage >= 2:
            # Cross-sector policy claim hitting the exact same macro cluster & compatible role
            prio = 0.5 + compute_claim_weight(c, as_of_date)
            scored.append((prio, c))

    scored.sort(key=lambda pair: pair[0], reverse=True)
    return tuple(c for _, c in scored[:6])


def build_company_policy_context(
    *,
    isin: str,
    name: str,
    canonical_sector: str,
    sub_sector: str = "",
    value_chain_role: str = "all",
    archetype: str = "",
    claims: Iterable[PolicyClaim] = (),
    house_thesis: HousePolicyThesis | None = None,
    indexed_metrics: Mapping[str, Any] | None = None,
    as_of_date: str | None = None,
    analyst_config: AnalystQueryConfig | None = None,
    symbol: str = "",
    quant_pulse_summary: str = "",
    survey_sentiment_summary: str = "",
    execution_trend: Mapping[str, Any] | None = None,
) -> CompanyPolicyContext:
    """Assemble targeted policy claims, sub-sector lens, and analyst query overrides."""
    eff_date = as_of_date or datetime.now(UTC).date().isoformat()
    norm_isin = isin.strip().upper()
    norm_sym = symbol.strip().upper()
    cfg = analyst_config or AnalystQueryConfig.empty()

    co_tuning = cfg.companies.get(norm_isin) or (cfg.companies.get(norm_sym) if norm_sym else None)

    sub = (
        (co_tuning.sub_sector if co_tuning and co_tuning.sub_sector else "")
        or (sub_sector or "").strip()
        or "general_equity"
    )
    role = (
        (co_tuning.value_chain_role if co_tuning and co_tuning.value_chain_role else "")
        or (value_chain_role or "all").strip().lower()
        or "all"
    )
    lens = cfg.sub_sectors.get(sub) or SUB_SECTOR_VERIFICATION_LENSES.get(sub, _FALLBACK_LENS)

    bound = _claims_for_company(
        canonical_sector, role, claims, eff_date, lens.default_clusters
    )
    thesis_txt = ""
    if house_thesis is not None:
        thesis_txt = (
            f"{house_thesis.thesis_name} ({house_thesis.structural_theme}, "
            f"score {house_thesis.structural_score:+.0f}): {house_thesis.rationale.strip()}"
        )

    metrics = dict(indexed_metrics or {})
    present = {
        k: v for k, v in metrics.items()
        if k in CORE_METRIC_KEYS and v not in (None, "", "None")
    }
    missing = tuple(k for k in CORE_METRIC_KEYS if k not in present)

    clusters: list[str] = list(lens.default_clusters)
    for c in bound:
        for cl in c.affected_clusters:
            if cl not in clusters:
                clusters.append(cl)

    # Merge analyst-pinned focus & risks ahead of baseline lens
    merged_focus = list(co_tuning.verification_focus) if co_tuning else []
    for f_item in lens.verification_focus:
        if f_item not in merged_focus:
            merged_focus.append(f_item)

    merged_risks = list(co_tuning.falsification_risks) if co_tuning else []
    for r_item in lens.falsification_risks:
        if r_item not in merged_risks:
            merged_risks.append(r_item)

    trend_summary = ""
    if isinstance(execution_trend, Mapping) and execution_trend:
        t_reg = str(execution_trend.get("trend_regime") or "")
        t_dma = str(execution_trend.get("dma_state") or "")
        t_div = str(execution_trend.get("divergence_signal") or "")
        t_pats = [str(p) for p in (execution_trend.get("detected_patterns") or ()) if p]
        t_notes = [str(n) for n in (execution_trend.get("evidence_notes") or ()) if n]
        parts = [p for p in (
            f"regime={t_reg}" if t_reg else "",
            f"dma={t_dma}" if t_dma else "",
            f"divergence={t_div}" if t_div and t_div != "NONE" else "",
            f"patterns={','.join(t_pats)}" if t_pats else "",
        ) if p]
        if t_notes:
            parts.append(f"notes={'; '.join(t_notes[:2])}")
        trend_summary = " | ".join(parts)
        if t_pats:
            merged_risks.insert(
                0,
                f"Investigate detected financial series anomaly ({', '.join(t_pats)}) in recent quarters/concalls",
            )

    claim_theme = bound[0].sub_theme.replace("_", " ") if bound else ""
    year_hint = eff_date[:4]
    tmpl_vars = {
        "name": name.strip(),
        "isin": norm_isin,
        "sector": canonical_sector.strip(),
        "sub_sector_label": lens.label,
        "year": year_hint,
        "claim_theme": claim_theme,
    }
    pinned = tuple(
        q for q in (render_query_template(t, **tmpl_vars) for t in (co_tuning.custom_queries if co_tuning else ())) if q
    )
    sub_qs = tuple(
        q for q in (render_query_template(t, **tmpl_vars) for t in lens.query_templates) if q
    )

    return CompanyPolicyContext(
        isin=norm_isin,
        name=name.strip(),
        canonical_sector=canonical_sector.strip(),
        sub_sector=sub,
        sub_sector_label=lens.label,
        value_chain_role=role,
        archetype=archetype.strip(),
        as_of_date=eff_date,
        house_thesis_summary=thesis_txt,
        bound_claims=bound,
        verification_focus=tuple(merged_focus),
        falsification_risks=tuple(merged_risks),
        macro_clusters=tuple(clusters),
        indexed_metrics_summary=present,
        missing_metric_keys=missing,
        custom_queries=pinned,
        sub_sector_queries=sub_qs,
        quant_pulse_summary=quant_pulse_summary.strip(),
        survey_sentiment_summary=survey_sentiment_summary.strip(),
        execution_trend_summary=trend_summary,
    )


def build_default_company_queries(ctx: CompanyPolicyContext) -> list[str]:
    """Build prioritized niche + policy + analyst-tuned search queries."""
    year_hint = ctx.as_of_date[:4]
    queries: list[str] = []

    def _add(q: str) -> None:
        cleaned = q.strip()
        if cleaned and cleaned not in queries:
            queries.append(cleaned)

    for q in ctx.custom_queries:
        _add(q)
    for q in ctx.sub_sector_queries:
        _add(q)

    if len(queries) < 3 and ctx.verification_focus:
        _add(f"{ctx.name} {ctx.sub_sector_label} {ctx.verification_focus[0]} FY26 {year_hint}")

    if len(queries) < 3 and ctx.bound_claims:
        top_claim = ctx.bound_claims[0]
        _add(
            f"{ctx.name} impact {top_claim.sub_theme.replace('_', ' ')} "
            f"{top_claim.mechanism.replace('_', ' ')} earnings concall {year_hint}"
        )

    if ctx.missing_metric_keys:
        need = ", ".join(ctx.missing_metric_keys[:5])
        _add(f"{ctx.name} {need} FY26 FY27 screener quarterly results")
    elif not queries:
        _add(f"{ctx.name} quarterly order book capex commissioning guidance {year_hint}")

    return queries[:4]


def format_policy_context_brief(ctx: CompanyPolicyContext) -> str:
    """Render concise readable prompt block for planner & extractor nodes."""
    lines = [
        f"Company: {ctx.name} ({ctx.isin})",
        f"Sector / Sub-sector: {ctx.canonical_sector} -> {ctx.sub_sector_label} (role: {ctx.value_chain_role})",
    ]
    if ctx.house_thesis_summary:
        lines.append(f"House Structural Thesis: {ctx.house_thesis_summary}")
    if ctx.survey_sentiment_summary:
        lines.append(f"Official Economic Survey Sentiment: {ctx.survey_sentiment_summary}")
    if ctx.quant_pulse_summary:
        lines.append(f"Official India Quant Flow & Output Pulse: {ctx.quant_pulse_summary}")
    if ctx.execution_trend_summary:
        lines.append(f"Company Multi-Period Execution & Price Trend: {ctx.execution_trend_summary}")

    if ctx.bound_claims:
        lines.append("Bound Official/Policy Claims to Test:")
        for c in ctx.bound_claims[:4]:
            lines.append(
                f"  - [{c.claim_id} | {c.source_type.upper()} {c.published_date} | stage={c.commitment_stage} | "
                f"{c.direction} for {c.value_chain_role}] {c.magnitude_note or c.sub_theme} :: \"{c.exact_quote[:160]}\""
            )
    else:
        lines.append("Bound Official/Policy Claims: None directly indexed for this niche yet.")

    lines.append("Sub-sector Walk-vs-Talk Checkpoints:")
    for focus in ctx.verification_focus:
        lines.append(f"  - {focus}")

    if ctx.custom_queries:
        lines.append("Analyst-Pinned Company Queries:")
        for q in ctx.custom_queries:
            lines.append(f"  - {q}")
    elif ctx.sub_sector_queries:
        lines.append("Analyst Sub-Sector Query Templates:")
        for q in ctx.sub_sector_queries:
            lines.append(f"  - {q}")

    if ctx.indexed_metrics_summary:
        kv = ", ".join(f"{k}={v}" for k, v in ctx.indexed_metrics_summary.items())
        lines.append(f"Already Grounded Numeric Metrics (do not contradiction-guess): {kv}")
    if ctx.missing_metric_keys:
        lines.append(f"Missing Numeric Metrics: {', '.join(ctx.missing_metric_keys)}")

    return "\n".join(lines)
