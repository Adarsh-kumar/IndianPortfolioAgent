"""
Top-Down Macro/Capex/Policy -> Bottom-Up Sub-Sector Execution Engine.
Pure Python, zero DB or web imports.

Closes the gap between 35-sector macro averages and stock fundamentals by:
1. Scoring granular ``sub_sector``s against macro capex, rates, China PPI, and US demand
2. Binding extracted ``PolicyClaim`` tailwinds & defined policy risks per sub-sector/role
3. Rolling up constituent medians (growth, ROCE, P/E, D/E, margins, WC days, capex)
   from NSE-500 scorecards to classify ``ALIGNED_EXECUTION`` vs ``PROMISE_EXECUTION_LAG``.
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from statistics import median
from typing import Any

from indian_portfolio_agent.analysis.macro_regime import (
    GlobalMacroSnapshot,
    MacroRegimeAssessment,
)
from indian_portfolio_agent.analysis.policy_claims import (
    HousePolicyThesis,
    PolicyClaim,
    active_claims_as_of,
    compute_claim_weight,
)
from indian_portfolio_agent.analysis.sector_matrix import SectorSensitivity, _macro_signals
from indian_portfolio_agent.analysis.sector_quant_pulse import SectorQuantPulse
from indian_portfolio_agent.analysis.survey_sentiment import SurveySectorSentiment

# Distinct macro/capex sensitivities per granular sub_sector.
SUB_SECTOR_SENSITIVITIES: dict[str, SectorSensitivity] = {
    "specialty_chemicals": SectorSensitivity(china_dumping=-1.0, us_demand=0.7, brent_input=-0.6, govt_capex=0.2, rate_easing=0.2, default_stage=3),
    "cdmo_api_pharma": SectorSensitivity(china_dumping=-0.2, us_demand=0.9, brent_input=-0.1, rate_easing=0.1, default_stage=4),
    "pharma_formulations": SectorSensitivity(china_dumping=-0.3, us_demand=0.7, reg_headwind=-0.2, rate_easing=0.1, default_stage=3),
    "hospitals_diagnostics": SectorSensitivity(rate_easing=0.2, reg_headwind=0, default_stage=3),
    "defence_aerospace": SectorSensitivity(govt_capex=1.0, us_demand=0.3, rate_easing=0.2, reg_headwind=1, default_stage=4),
    "capital_goods_grid_power": SectorSensitivity(govt_capex=1.0, china_dumping=-0.3, rate_easing=0.6, reg_headwind=1, default_stage=4),
    "electronics_ems": SectorSensitivity(govt_capex=0.8, china_dumping=-0.5, us_demand=0.5, rate_easing=0.3, default_stage=3),
    "industrial_precision_mfg": SectorSensitivity(govt_capex=0.7, us_demand=0.6, china_dumping=-0.6, rate_easing=0.3, default_stage=3),
    "exchanges_wealth_amc": SectorSensitivity(rate_easing=0.9, govt_capex=0.2, reg_headwind=-1, default_stage=4),
    "housing_finance": SectorSensitivity(rate_easing=1.0, govt_capex=0.5, default_stage=4),
    "nbfc_credit": SectorSensitivity(rate_easing=1.0, reg_headwind=-1, default_stage=3),
    "banks": SectorSensitivity(rate_easing=0.9, govt_capex=0.3, default_stage=4),
    "insurance": SectorSensitivity(rate_easing=0.7, default_stage=3),
    "consumer_internet_platforms": SectorSensitivity(rate_easing=0.5, us_demand=0.2, default_stage=3),
    "it_services_erd": SectorSensitivity(us_demand=1.0, rate_easing=0.2, default_stage=3),
    "apparel_textile_exporters": SectorSensitivity(us_demand=0.9, china_dumping=-0.4, rate_easing=0.2, default_stage=3),
    "water_treatment_epc": SectorSensitivity(govt_capex=1.0, rate_easing=0.4, reg_headwind=1, default_stage=3),
    "power_generation_renewables": SectorSensitivity(govt_capex=0.8, china_dumping=-0.4, rate_easing=0.5, default_stage=3),
    "power_transmission": SectorSensitivity(govt_capex=1.0, rate_easing=0.6, default_stage=4),
    "auto_components": SectorSensitivity(us_demand=0.6, china_dumping=-0.5, rate_easing=0.6, default_stage=3),
    "auto_oems": SectorSensitivity(rate_easing=0.8, brent_input=-0.5, china_dumping=-0.2, default_stage=4),
    "epc_construction_materials": SectorSensitivity(govt_capex=1.0, rate_easing=0.6, brent_input=-0.3, default_stage=4),
    "metals_mining": SectorSensitivity(china_dumping=-1.0, govt_capex=0.7, default_stage=3),
    "oil_gas_energy": SectorSensitivity(brent_input=0.8, reg_headwind=-1, default_stage=3),
    "real_estate_developers": SectorSensitivity(rate_easing=1.0, govt_capex=0.4, default_stage=4),
    "telecom_infra": SectorSensitivity(govt_capex=0.6, rate_easing=0.4, default_stage=3),
    "consumer_fmcg_durables": SectorSensitivity(rate_easing=0.5, brent_input=-0.4, china_dumping=0.3, default_stage=3),
    "consumer_retail_services": SectorSensitivity(rate_easing=0.5, brent_input=-0.2, default_stage=3),
    "logistics_ports": SectorSensitivity(govt_capex=0.8, brent_input=-0.6, rate_easing=0.3, default_stage=3),
}

_SUB_SECTOR_TO_DEFAULT_ROLE: dict[str, str] = {
    "specialty_chemicals": "upstream_producer",
    "cdmo_api_pharma": "exporter",
    "pharma_formulations": "exporter",
    "it_services_erd": "exporter",
    "apparel_textile_exporters": "exporter",
    "auto_components": "exporter",
    "capital_goods_grid_power": "upstream_producer",
    "industrial_precision_mfg": "upstream_producer",
    "metals_mining": "upstream_producer",
    "oil_gas_energy": "upstream_producer",
}


@dataclass(frozen=True)
class SubSectorExecutionView:
    """Macro + Policy vs Bottom-Up Constituent Execution synthesis for one ``sub_sector``."""

    sub_sector: str
    canonical_sector: str
    top_down_score: float          # -100..+100 (macro capex/rates/China + policy claims)
    macro_capex_score: float       # -100..+100 pure macro driver component
    net_policy_score: float        # -100..+100 active policy claims + house thesis
    top_down_regime: str           # TAILWIND | BALANCED | HEADWIND
    bottom_up_execution: str       # STRONG | MODERATE | WEAK | NO_DATA
    execution_verdict: str         # ALIGNED_EXECUTION | PROMISE_EXECUTION_LAG | COUNTER_CYCLE_RESILIENT | STRESSED_BOTH | INSUFFICIENT_DATA
    verdict_note: str
    constituent_count: int = 0
    pct_stage_3_plus: float | None = None
    median_rev_growth_pct: float | None = None
    median_ebitda_margin_pct: float | None = None
    median_roce_pct: float | None = None
    median_pe_ratio: float | None = None
    median_debt_to_equity: float | None = None
    median_wc_days: float | None = None
    median_capex_to_revenue_pct: float | None = None
    pct_accelerating_or_inflecting: float | None = None
    pct_above_200dma: float | None = None
    breadth_regime: str = "UNKNOWN"
    defined_policy_risks: tuple[dict[str, Any], ...] = ()
    active_tailwind_claims: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            **asdict(self),
            "defined_policy_risks": list(self.defined_policy_risks),
            "active_tailwind_claims": list(self.active_tailwind_claims),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> SubSectorExecutionView:
        return cls(
            sub_sector=str(raw.get("sub_sector") or ""),
            canonical_sector=str(raw.get("canonical_sector") or ""),
            top_down_score=float(raw.get("top_down_score", 0.0)),
            macro_capex_score=float(raw.get("macro_capex_score", 0.0)),
            net_policy_score=float(raw.get("net_policy_score", 0.0)),
            top_down_regime=str(raw.get("top_down_regime") or "BALANCED"),
            bottom_up_execution=str(raw.get("bottom_up_execution") or "NO_DATA"),
            execution_verdict=str(raw.get("execution_verdict") or "INSUFFICIENT_DATA"),
            verdict_note=str(raw.get("verdict_note") or ""),
            constituent_count=int(raw.get("constituent_count", 0)),
            pct_stage_3_plus=raw.get("pct_stage_3_plus"),
            median_rev_growth_pct=raw.get("median_rev_growth_pct"),
            median_ebitda_margin_pct=raw.get("median_ebitda_margin_pct"),
            median_roce_pct=raw.get("median_roce_pct"),
            median_pe_ratio=raw.get("median_pe_ratio"),
            median_debt_to_equity=raw.get("median_debt_to_equity"),
            median_wc_days=raw.get("median_wc_days"),
            median_capex_to_revenue_pct=raw.get("median_capex_to_revenue_pct"),
            pct_accelerating_or_inflecting=raw.get("pct_accelerating_or_inflecting"),
            pct_above_200dma=raw.get("pct_above_200dma"),
            breadth_regime=str(raw.get("breadth_regime") or "UNKNOWN"),
            defined_policy_risks=tuple(raw.get("defined_policy_risks") or ()),
            active_tailwind_claims=tuple(raw.get("active_tailwind_claims") or ()),
        )


def _median_or_none(vals: list[float]) -> float | None:
    if not vals:
        return None
    return round(float(median(vals)), 2)


def derive_sub_sector_execution_views(
    *,
    macro_snap: GlobalMacroSnapshot,
    macro_assess: MacroRegimeAssessment,
    claims: Iterable[PolicyClaim],
    theses: Mapping[str, HousePolicyThesis],
    security_master: Mapping[str, Mapping[str, str]],
    company_scorecards: Mapping[str, Mapping[str, Any]],
    as_of_date: str | None = None,
    survey_sentiments: Mapping[str, SurveySectorSentiment] | None = None,
    quant_pulses: Mapping[str, SectorQuantPulse] | None = None,
) -> dict[str, SubSectorExecutionView]:
    """Synthesize macro capex/policy signals vs bottom-up NSE-500 fundamentals per sub-sector."""
    eff_date = as_of_date or macro_assess.as_of_date
    sigs = _macro_signals(macro_snap, macro_assess)
    active = active_claims_as_of(claims, eff_date)
    s_map = survey_sentiments or {}
    q_map = quant_pulses or {}

    # Group securities & their scorecards by sub_sector
    by_sub_cards: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    sub_to_canonical: dict[str, str] = {}
    for isin, meta in security_master.items():
        sub = str(meta.get("sub_sector") or "").strip()
        sec = str(meta.get("canonical_sector") or "").strip()
        if not sub or sub == "general_equity":
            continue
        if sec and sec != "Unmapped":
            sub_to_canonical.setdefault(sub, sec)
        sc = company_scorecards.get(isin.upper())
        if sc is not None:
            by_sub_cards[sub].append(sc)

    all_subs = sorted(set(SUB_SECTOR_SENSITIVITIES) | set(sub_to_canonical) | set(by_sub_cards))
    out: dict[str, SubSectorExecutionView] = {}

    for sub in all_subs:
        canon = sub_to_canonical.get(sub, "")
        sens = SUB_SECTOR_SENSITIVITIES.get(sub, SectorSensitivity())
        role = _SUB_SECTOR_TO_DEFAULT_ROLE.get(sub, "domestic_platform")

        # 1. Macro Capex / Rates / China / US score (-100..+100)
        trade_sig = sens.china_dumping * sigs["china_sig"] + sens.us_demand * sigs["us_sig"]
        fiscal_sig = sens.govt_capex * sigs["fiscal_sig"]
        rate_sig = sens.rate_easing * sigs["rate_sig"]
        input_sig = sens.brent_input * sigs["brent_sig"]
        raw_macro = (trade_sig * 0.30 + fiscal_sig * 0.30 + rate_sig * 0.25 + input_sig * 0.15)
        macro_score = round(max(-100.0, min(100.0, raw_macro * 50.0)), 1)

        # 2. Scoped Policy Claims & Defined Risks
        rel_claims = [
            c for c in active
            if (not canon or c.sector == canon) and c.value_chain_role in {"all", role}
        ]
        net_num = 0.0
        net_den = 0.0
        risk_items: list[dict[str, Any]] = []
        tailwind_notes: list[str] = []
        for c in rel_claims:
            w = compute_claim_weight(c, eff_date)
            sign = 1.0 if c.direction == "tailwind" else (-1.0 if c.direction == "headwind" else 0.0)
            net_num += sign * w
            net_den += w
            if c.direction in {"headwind", "mixed"}:
                risk_items.append({
                    "claim_id": c.claim_id,
                    "mechanism": c.mechanism,
                    "direction": c.direction,
                    "role": c.value_chain_role,
                    "clusters": list(c.affected_clusters),
                    "summary": c.magnitude_note or c.sub_theme,
                    "published_date": c.published_date,
                })
            elif c.direction == "tailwind":
                tailwind_notes.append(f"[{c.source_type.upper()} {c.published_date}] {c.magnitude_note or c.sub_theme}")

        claim_score = (net_num / net_den) * 100.0 if net_den > 0 else 0.0
        thesis = theses.get(canon) if canon else None
        survey = s_map.get(canon) if canon else None
        s_val = survey.sentiment_score if survey is not None else None
        if thesis is not None and s_val is not None and rel_claims:
            policy_score = round(0.40 * thesis.structural_score + 0.30 * s_val + 0.30 * claim_score, 1)
        elif thesis is not None and s_val is not None:
            policy_score = round(0.55 * thesis.structural_score + 0.45 * s_val, 1)
        elif thesis is not None and rel_claims:
            policy_score = round(0.45 * thesis.structural_score + 0.55 * claim_score, 1)
        elif s_val is not None and rel_claims:
            policy_score = round(0.50 * s_val + 0.50 * claim_score, 1)
        elif thesis is not None:
            policy_score = round(float(thesis.structural_score), 1)
        elif s_val is not None:
            policy_score = round(float(s_val), 1)
        else:
            policy_score = round(claim_score, 1)

        top_down = 0.55 * macro_score + 0.45 * policy_score
        q_pulse = q_map.get(sub) or (q_map.get(canon) if canon else None)
        if q_pulse is not None:
            top_down = 0.80 * top_down + 0.20 * q_pulse.execution_pulse_score
        top_down = round(max(-100.0, min(100.0, top_down)), 1)
        td_regime = "TAILWIND" if top_down >= 20.0 else ("HEADWIND" if top_down <= -20.0 else "BALANCED")

        # 3. Bottom-Up NSE-500 Constituent Execution Rollup
        cards = by_sub_cards.get(sub, [])
        rev_gs: list[float] = []
        ebitda_ms: list[float] = []
        roces: list[float] = []
        pes: list[float] = []
        dtes: list[float] = []
        wcs: list[float] = []
        capex_revs: list[float] = []
        stage3_cnt = 0
        trend_with_hist = 0
        trend_pos_cnt = 0
        dma_cnt = 0
        above_200_cnt = 0

        for sc in cards:
            if int(sc.get("company_stage", 0)) >= 3:
                stage3_cnt += 1
            et = sc.get("execution_trend")
            if isinstance(et, Mapping):
                reg = str(et.get("trend_regime") or "INSUFFICIENT_HISTORY")
                if reg != "INSUFFICIENT_HISTORY":
                    trend_with_hist += 1
                    if reg in {"ACCELERATING", "HARVEST_INFLECTION"} or float(et.get("trend_score", 0.0)) >= 15.0:
                        trend_pos_cnt += 1
                p_200 = et.get("price_vs_200dma_pct")
                if isinstance(p_200, (int, float)) and not isinstance(p_200, bool):
                    dma_cnt += 1
                    if float(p_200) >= 0.0:
                        above_200_cnt += 1
            fr = sc.get("financial_ratios") or sc.get("raw_metrics") or {}
            if isinstance(fr, Mapping):
                for key, target in (
                    ("rev_growth_yoy_pct", rev_gs),
                    ("ebitda_margin_pct", ebitda_ms),
                    ("roce_pct", roces),
                    ("pe_ratio", pes),
                    ("debt_to_equity", dtes),
                    ("wc_days", wcs),
                    ("capex_to_revenue_pct", capex_revs),
                ):
                    val = fr.get(key)
                    if isinstance(val, (int, float)) and not isinstance(val, bool):
                        target.append(float(val))

        n = len(cards)
        med_rev = _median_or_none(rev_gs)
        med_ebitda_m = _median_or_none(ebitda_ms)
        med_roce = _median_or_none(roces)
        med_pe = _median_or_none(pes)
        med_dte = _median_or_none(dtes)
        med_wc = _median_or_none(wcs)
        med_capex_rev = _median_or_none(capex_revs)
        pct_s3 = round((stage3_cnt / n) * 100.0, 1) if n > 0 else None
        pct_accel = round((trend_pos_cnt / trend_with_hist) * 100.0, 1) if trend_with_hist > 0 else None
        pct_200 = round((above_200_cnt / dma_cnt) * 100.0, 1) if dma_cnt > 0 else None
        if pct_accel is None:
            breadth_regime = "UNKNOWN"
        elif pct_accel >= 60.0:
            breadth_regime = "CYCLE_BROADENING"
        elif pct_accel < 25.0:
            breadth_regime = "ISOLATED_OUTLIER"
        else:
            breadth_regime = "SELECTIVE"

        if n == 0:
            bu_exec = "NO_DATA"
        else:
            bu_pts = 0
            if med_rev is not None:
                bu_pts += 2 if med_rev >= 15.0 else (1 if med_rev >= 8.0 else -1)
            if med_roce is not None:
                bu_pts += 2 if med_roce >= 16.0 else (1 if med_roce >= 11.0 else -1)
            if pct_s3 is not None:
                bu_pts += 2 if pct_s3 >= 40.0 else (1 if pct_s3 >= 20.0 else -1)
            if med_wc is not None and med_wc > 150.0:
                bu_pts -= 1
            bu_exec = "STRONG" if bu_pts >= 4 else ("MODERATE" if bu_pts >= 1 else "WEAK")

        if bu_exec == "NO_DATA":
            verdict = "INSUFFICIENT_DATA"
            note = f"No scored constituents in {sub} yet; top-down signal is {td_regime} ({top_down:+.1f})."
        elif td_regime == "TAILWIND" and bu_exec in {"STRONG", "MODERATE"}:
            verdict = "ALIGNED_EXECUTION"
            note = f"Macro/policy tailwind ({top_down:+.1f}) confirmed by {bu_exec.lower()} sub-sector fundamentals (med growth {med_rev}%, ROCE {med_roce}%)."
        elif td_regime == "TAILWIND" and bu_exec == "WEAK":
            verdict = "PROMISE_EXECUTION_LAG"
            note = f"Macro/policy tailwind ({top_down:+.1f}) has not translated into constituent execution yet (med growth {med_rev}%, ROCE {med_roce}%)."
        elif td_regime in {"BALANCED", "HEADWIND"} and bu_exec == "STRONG":
            verdict = "COUNTER_CYCLE_RESILIENT"
            note = f"Strong sub-sector execution (med growth {med_rev}%, ROCE {med_roce}%) despite {td_regime.lower()} macro/policy friction."
        elif td_regime == "BALANCED" and bu_exec == "MODERATE":
            verdict = "NEUTRAL_BALANCED"
            note = f"Balanced top-down backdrop ({top_down:+.1f}) with steady constituent execution (med growth {med_rev}%, ROCE {med_roce}%)."
        else:
            verdict = "STRESSED_BOTH"
            note = f"{td_regime} macro/policy environment paired with {bu_exec.lower()} constituent execution."

        if q_pulse is not None and q_pulse.citation:
            note = f"{note} {q_pulse.citation}"

        out[sub] = SubSectorExecutionView(
            sub_sector=sub,
            canonical_sector=canon,
            top_down_score=top_down,
            macro_capex_score=macro_score,
            net_policy_score=policy_score,
            top_down_regime=td_regime,
            bottom_up_execution=bu_exec,
            execution_verdict=verdict,
            verdict_note=note,
            constituent_count=n,
            pct_stage_3_plus=pct_s3,
            median_rev_growth_pct=med_rev,
            median_ebitda_margin_pct=med_ebitda_m,
            median_roce_pct=med_roce,
            median_pe_ratio=med_pe,
            median_debt_to_equity=med_dte,
            median_wc_days=med_wc,
            median_capex_to_revenue_pct=med_capex_rev,
            pct_accelerating_or_inflecting=pct_accel,
            pct_above_200dma=pct_200,
            breadth_regime=breadth_regime,
            defined_policy_risks=tuple(risk_items[:6]),
            active_tailwind_claims=tuple(tailwind_notes[:4]),
        )

    return out
