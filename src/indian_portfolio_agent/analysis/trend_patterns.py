"""
Multi-Period Execution & Price-DMA Pattern Engine.
Pure Python, zero DB or web imports.

Quantifies second-derivative execution momentum across historical quarterly,
annual, and technical price-DMA series (look-ahead safe via ``published_at``):
1. Quarterly growth acceleration & margin expansion/compression streaks
2. Annual Capex -> ROCE / Asset Turnover / FCF harvest inflection vs capital sink
3. Balance-sheet deleveraging vs silent working-capital stretch
4. Technical 50/200 DMA regime vs fundamental execution divergence diagnostics
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from statistics import median
from typing import Any


def _f(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        num = float(val)
    except (TypeError, ValueError):
        return None
    return num if (num == num and abs(num) != float("inf")) else None


@dataclass(frozen=True)
class ExecutionTrendSummary:
    """Deterministic time-series execution & price divergence summary."""

    trend_score: float                  # -100..+100
    trend_regime: str                   # ACCELERATING | HARVEST_INFLECTION | STEADY | DECELERATING | DETERIORATING | INSUFFICIENT_HISTORY
    dma_state: str                      # BULLISH_50_ABOVE_200 | BEARISH_50_BELOW_200 | MIXED | UNKNOWN
    divergence_signal: str              # CONFIRMED_UPTREND | NARRATIVE_OUTRUNNING_NUMBERS | FUNDAMENTAL_PRICE_DISLOCATION | CONFIRMED_DOWNTREND | NEUTRAL
    detected_patterns: tuple[str, ...] = ()
    evidence_notes: tuple[str, ...] = ()
    quarterly_periods: int = 0
    annual_periods: int = 0
    has_price_dma: bool = False
    price_vs_200dma_pct: float | None = None
    dma_50_vs_200_pct: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            **asdict(self),
            "detected_patterns": list(self.detected_patterns),
            "evidence_notes": list(self.evidence_notes),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> ExecutionTrendSummary:
        return cls(
            trend_score=float(raw.get("trend_score", 0.0)),
            trend_regime=str(raw.get("trend_regime") or "INSUFFICIENT_HISTORY"),
            dma_state=str(raw.get("dma_state") or "UNKNOWN"),
            divergence_signal=str(raw.get("divergence_signal") or "NEUTRAL"),
            detected_patterns=tuple(raw.get("detected_patterns") or ()),
            evidence_notes=tuple(raw.get("evidence_notes") or ()),
            quarterly_periods=int(raw.get("quarterly_periods", 0)),
            annual_periods=int(raw.get("annual_periods", 0)),
            has_price_dma=bool(raw.get("has_price_dma", False)),
            price_vs_200dma_pct=_f(raw.get("price_vs_200dma_pct")),
            dma_50_vs_200_pct=_f(raw.get("dma_50_vs_200_pct")),
        )


def _normalize_history_records(
    records: Iterable[Mapping[str, Any]],
    *,
    as_of_date: str | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any] | None]:
    quarterly: list[tuple[str, dict[str, Any]]] = []
    annual: list[tuple[str, dict[str, Any]]] = []
    technical: list[tuple[str, dict[str, Any]]] = []

    for rec in records:
        p_type = str(rec.get("period_type") or "").strip().lower()
        p_end = str(rec.get("period_end") or "").strip()
        pub_at = str(rec.get("published_at") or p_end).strip()
        if not p_end:
            continue
        if as_of_date and pub_at > as_of_date:
            continue
        metrics = dict(rec.get("metrics") or rec)
        if p_type == "quarterly":
            quarterly.append((p_end, metrics))
        elif p_type == "annual":
            annual.append((p_end, metrics))
        elif p_type == "technical":
            technical.append((p_end, metrics))

    quarterly.sort(key=lambda pair: pair[0])
    annual.sort(key=lambda pair: pair[0])
    technical.sort(key=lambda pair: pair[0])

    q_list = [{"period_end": d, **m} for d, m in quarterly]
    a_list = [{"period_end": d, **m} for d, m in annual]
    t_latest = {"period_end": technical[-1][0], **technical[-1][1]} if technical else None
    return q_list, a_list, t_latest


def analyze_execution_trend(
    history_records: Iterable[Mapping[str, Any]],
    *,
    as_of_date: str | None = None,
    pe_ratio: float | None = None,
    debt_to_equity: float | None = None,
) -> ExecutionTrendSummary:
    """Compute second-derivative fundamental patterns & DMA divergence cleanly."""
    quarterly, annual, tech = _normalize_history_records(history_records, as_of_date=as_of_date)

    patterns: list[str] = []
    notes: list[str] = []
    score = 0.0

    # ── 1. Quarterly Revenue Growth Acceleration & YoY Margin Streaks ──────
    rev_g_series: list[float] = []
    for i, q in enumerate(quarterly):
        rg = _f(q.get("rev_growth_yoy_pct"))
        if rg is None and i >= 4:
            cur_r = _f(q.get("revenue_inr_cr"))
            prev_r = _f(quarterly[i - 4].get("revenue_inr_cr"))
            if cur_r is not None and prev_r is not None and prev_r > 0:
                rg = round((cur_r / prev_r - 1.0) * 100.0, 2)
        if rg is not None:
            rev_g_series.append(rg)

    if len(rev_g_series) >= 4:
        recent_2q = sum(rev_g_series[-2:]) / 2.0
        prior_2q = sum(rev_g_series[-4:-2]) / 2.0
        accel = recent_2q - prior_2q
        if accel >= 3.0 and recent_2q >= 8.0:
            patterns.append("EARNINGS_ACCELERATING")
            notes.append(f"Quarterly sales growth accelerated {prior_2q:.1f}% -> {recent_2q:.1f}% YoY (2Q/2Q)")
            score += 25.0
        elif accel <= -4.0:
            patterns.append("DECELERATING_GROWTH")
            notes.append(f"Quarterly sales growth slowed {prior_2q:.1f}% -> {recent_2q:.1f}% YoY (2Q/2Q)")
            score -= 22.0
        elif recent_2q >= 12.0:
            score += 12.0
            notes.append(f"Steady double-digit quarterly revenue cadence ({recent_2q:.1f}% YoY)")

    yoy_margin_deltas = [
        v for q in quarterly if (v := _f(q.get("margin_delta_yoy_bps"))) is not None
    ]
    q_margins = [
        v for q in quarterly if (v := _f(q.get("ebitda_margin_pct"))) is not None
    ]
    if len(yoy_margin_deltas) >= 2:
        if yoy_margin_deltas[-1] >= 100.0 and yoy_margin_deltas[-2] >= 100.0:
            patterns.append("MARGIN_EXPANSION_STREAK")
            notes.append(
                f"EBITDA margin expanded YoY for 2+ quarters ({yoy_margin_deltas[-2]:+.0f}, {yoy_margin_deltas[-1]:+.0f} bps)"
            )
            score += 18.0
        elif yoy_margin_deltas[-1] <= -150.0 and yoy_margin_deltas[-2] <= -150.0:
            if rev_g_series and rev_g_series[-1] >= 10.0:
                patterns.append("PROFITLESS_GROWTH")
                notes.append(
                    f"Revenue +{(rev_g_series[-1]):.1f}% while EBITDA margin shrank consecutive quarters ({yoy_margin_deltas[-1]:+.0f} bps)"
                )
                score -= 22.0
            else:
                score -= 12.0
    elif len(q_margins) >= 3:
        base_m = float(median(q_margins[:-2])) if len(q_margins) >= 4 else q_margins[0]
        if q_margins[-1] >= base_m + 1.5 and q_margins[-2] >= base_m + 0.5:
            patterns.append("MARGIN_EXPANSION_STREAK")
            notes.append(f"EBITDA margin holding +{q_margins[-1] - base_m:.1f}pp above earlier baseline ({base_m:.1f}% -> {q_margins[-1]:.1f}%)")
            score += 15.0
        elif rev_g_series and rev_g_series[-1] >= 10.0 and q_margins[-1] <= base_m - 2.0 and q_margins[-2] <= base_m - 1.0:
            patterns.append("PROFITLESS_GROWTH")
            notes.append(f"Top-line growth with multi-quarter margin erosion ({base_m:.1f}% -> {q_margins[-1]:.1f}%)")
            score -= 20.0

    # ── 2. Annual Capex -> Return Harvest Inflection vs Capital Sink ──────
    if len(annual) >= 3:
        roces = [_f(a.get("roce_pct")) for a in annual]
        capex_revs = [_f(a.get("capex_to_revenue_pct")) for a in annual]
        aturns = [_f(a.get("asset_turnover")) for a in annual]
        fcfs = [_f(a.get("fcf_inr_cr")) for a in annual]
        capexs = [_f(a.get("capex_inr_cr")) for a in annual]
        cfos = [_f(a.get("cfo_inr_cr")) for a in annual]

        r_cur, r_prev = roces[-1], roces[-2]
        at_cur, at_prev = aturns[-1], aturns[-2]
        prior_capex_vals = [v for v in capex_revs[:-1] if v is not None]
        prior_heavy = bool(prior_capex_vals and max(prior_capex_vals) >= 8.0)
        fcf_turning_pos = (
            fcfs[-1] is not None and fcfs[-1] > 0
            and ((fcfs[-2] is not None and fcfs[-2] <= 0) or (len(fcfs) >= 3 and fcfs[-3] is not None and fcfs[-3] <= 0))
        )
        aturn_up = at_cur is not None and at_prev is not None and at_cur > at_prev
        if prior_heavy and r_cur is not None and r_prev is not None and r_cur >= r_prev + 1.5 and (aturn_up or fcf_turning_pos):
            patterns.append("HARVEST_INFLECTION")
            notes.append(
                f"Capex gestation maturing: ROCE inflected {r_prev:.1f}% -> {r_cur:.1f}% with asset turn/FCF improvement"
            )
            score += 28.0

        # Chronic capital sink: capex > CFO across >=2 recent years with falling ROCE
        sink_yrs = 0
        for cx, cf in zip(capexs[-3:], cfos[-3:]):
            if cx is not None and cf is not None and cx > max(0.0, cf):
                sink_yrs += 1
        r_first = next((x for x in roces[:-1] if x is not None), None)
        if sink_yrs >= 2 and r_cur is not None and r_first is not None and r_cur <= r_first - 1.5:
            patterns.append("CHRONIC_CAPITAL_SINK")
            notes.append(f"Capex exceeded CFO in {sink_yrs}/3 years while ROCE declined ({r_first:.1f}% -> {r_cur:.1f}%)")
            score -= 26.0

    # ── 3. Balance-Sheet Deleveraging & Working Capital Drift ──────────────
    if len(annual) >= 2:
        nd_list = [(_f(a.get("net_debt_to_ebitda")) if _f(a.get("net_debt_to_ebitda")) is not None else _f(a.get("debt_to_equity"))) for a in annual]
        nd_clean = [x for x in nd_list if x is not None]
        ebitdas = [v for a in annual if (v := _f(a.get("ebitda_inr_cr"))) is not None]
        if len(nd_clean) >= 2 and nd_clean[-1] <= nd_clean[0] - 0.35 and nd_clean[-1] < nd_clean[-2] and (len(ebitdas) < 2 or ebitdas[-1] >= ebitdas[0] * 1.05):
            patterns.append("DELEVERAGING_COMPOUNDER")
            notes.append(f"Multi-year balance sheet deleveraging ({nd_clean[0]:.2f}x -> {nd_clean[-1]:.2f}x)")
            score += 18.0

        wcs = [v for a in annual if (v := _f(a.get("wc_days"))) is not None]
        cfo_ratios = [
            round(cf / eb, 2)
            for a in annual
            if (cf := _f(a.get("cfo_inr_cr"))) is not None and (eb := _f(a.get("ebitda_inr_cr"))) is not None and eb > 0
        ]
        wc_worsened = len(wcs) >= 2 and wcs[-1] >= wcs[-2] + 20.0 and wcs[-1] > 90.0
        weak_cfo_streak = len(cfo_ratios) >= 2 and cfo_ratios[-1] < 0.6 and cfo_ratios[-2] < 0.6
        if wc_worsened or weak_cfo_streak:
            patterns.append("SILENT_WC_STRETCH")
            detail = (
                f"WC days stretched {wcs[-2]:.0f}d -> {wcs[-1]:.0f}d"
                if wc_worsened
                else f"CFO/EBITDA < 0.60x for 2+ years ({cfo_ratios[-2]:.2f}x, {cfo_ratios[-1]:.2f}x)"
            )
            notes.append(detail)
            score -= 22.0

    # ── Classify Fundamental Trend Regime ──────────────────────────────────
    has_enough_fund = len(quarterly) >= 3 or len(annual) >= 2
    score = round(max(-100.0, min(100.0, score)), 1)

    if not has_enough_fund:
        regime = "INSUFFICIENT_HISTORY"
    elif "HARVEST_INFLECTION" in patterns and score >= 15.0:
        regime = "HARVEST_INFLECTION"
    elif score >= 25.0:
        regime = "ACCELERATING"
    elif score >= 5.0:
        regime = "STEADY"
    elif score <= -25.0:
        regime = "DETERIORATING"
    else:
        regime = "DECELERATING" if ("DECELERATING_GROWTH" in patterns or score < 0) else "STEADY"

    # ── 4. Price 50/200 DMA Regime vs Fundamental Execution Divergence ─────
    dma_state = "UNKNOWN"
    p_vs_200 = _f(tech.get("price_vs_200dma_pct")) if tech else None
    dma_50_200 = _f(tech.get("dma_50_vs_200_pct")) if tech else None
    close_p = _f(tech.get("close_price")) if tech else None
    dma50 = _f(tech.get("dma_50")) if tech else None
    dma200 = _f(tech.get("dma_200")) if tech else None

    if p_vs_200 is None and close_p is not None and dma200 is not None and dma200 > 0:
        p_vs_200 = round((close_p / dma200 - 1.0) * 100.0, 2)
    if dma_50_200 is None and dma50 is not None and dma200 is not None and dma200 > 0:
        dma_50_200 = round((dma50 / dma200 - 1.0) * 100.0, 2)

    has_dma = p_vs_200 is not None and dma_50_200 is not None
    if has_dma:
        if dma_50_200 > 0 and p_vs_200 >= 0:
            dma_state = "BULLISH_50_ABOVE_200"
        elif dma_50_200 < 0 and p_vs_200 < 0:
            dma_state = "BEARISH_50_BELOW_200"
        else:
            dma_state = "MIXED"

    divergence = "NEUTRAL"
    if has_dma and regime != "INSUFFICIENT_HISTORY":
        fund_pos = regime in {"ACCELERATING", "HARVEST_INFLECTION"} or (regime == "STEADY" and score >= 15.0)
        fund_neg = regime in {"DECELERATING", "DETERIORATING"}
        if p_vs_200 >= 0 and fund_neg and (pe_ratio is None or pe_ratio >= 30.0):
            divergence = "NARRATIVE_OUTRUNNING_NUMBERS"
            notes.append(f"Price +{p_vs_200:.1f}% above 200 DMA despite {regime.lower()} fundamental series")
        elif p_vs_200 < 0 and fund_pos and (debt_to_equity is None or debt_to_equity <= 0.8):
            divergence = "FUNDAMENTAL_PRICE_DISLOCATION"
            notes.append(f"Price {p_vs_200:.1f}% below 200 DMA while fundamentals show {regime.lower()} with clean leverage")
        elif dma_state == "BULLISH_50_ABOVE_200" and fund_pos:
            divergence = "CONFIRMED_UPTREND"
        elif p_vs_200 < 0 and fund_neg:
            divergence = "CONFIRMED_DOWNTREND"

    return ExecutionTrendSummary(
        trend_score=score,
        trend_regime=regime,
        dma_state=dma_state,
        divergence_signal=divergence,
        detected_patterns=tuple(patterns),
        evidence_notes=tuple(notes),
        quarterly_periods=len(quarterly),
        annual_periods=len(annual),
        has_price_dma=has_dma,
        price_vs_200dma_pct=p_vs_200,
        dma_50_vs_200_pct=dma_50_200,
    )
