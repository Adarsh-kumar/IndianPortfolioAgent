"""
Pure-Python official India quantitative execution-pulse compiler (Subtask 5).

Zero DB or network imports. Aggregates NSDL sector FPI flows, MoSPI IIP output
momentum, and RBI sectoral bank credit growth from ``india_sector_quant.yaml``
into canonical-sector and granular ``sub_sector`` execution pulses.
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class SectorQuantPulse:
    """Deterministic hard-flow execution summary for a sector or sub-sector."""

    key: str
    iip_yoy_pct: float | None = None
    iip_momentum_pp: float | None = None
    credit_yoy_pct: float | None = None
    fpi_90d_inr_cr: float | None = None
    fpi_flow_pct_auc: float | None = None
    cga_pace_delta_pp: float | None = None
    execution_pulse_score: float = 0.0   # -100..+100
    pulse_label: str = "MIXED"           # CONFIRMED | MIXED | DIVERGING
    citation: str = ""


def _clamp(val: float, lo: float = -100.0, hi: float = 100.0) -> float:
    return max(lo, min(hi, val))


def _num_or_none(v: Any) -> float | None:
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return float(v)
    return None


def _score_bucket(
    *,
    key: str,
    iip_yoys: list[float],
    iip_moms: list[float],
    credit_yoys: list[float],
    fpi_flows: list[float],
    fpi_aucs: list[float],
    cga_deltas: list[float],
    cga_pcts: list[float],
    fpi_as_of: str,
    iip_as_of: str,
    rbi_as_of: str,
    cga_as_of: str,
) -> SectorQuantPulse | None:
    if not (iip_yoys or credit_yoys or fpi_flows or cga_deltas):
        return None

    avg_iip = round(sum(iip_yoys) / len(iip_yoys), 2) if iip_yoys else None
    avg_mom = round(sum(iip_moms) / len(iip_moms), 2) if iip_moms else None
    avg_cred = round(sum(credit_yoys) / len(credit_yoys), 2) if credit_yoys else None
    sum_fpi = round(sum(fpi_flows), 1) if fpi_flows else None
    sum_auc = sum(fpi_aucs)
    fpi_pct = round((sum_fpi / sum_auc) * 100.0, 2) if (sum_fpi is not None and sum_auc > 0) else None
    avg_cga_delta = round(sum(cga_deltas) / len(cga_deltas), 1) if cga_deltas else None
    avg_cga_pct = round(sum(cga_pcts) / len(cga_pcts), 1) if cga_pcts else None

    weighted_num = 0.0
    weight_den = 0.0
    parts: list[str] = []

    if avg_iip is not None:
        mom = avg_mom or 0.0
        # +5% IIP YoY is neutral baseline; every +1% adds 6 pts, momentum adds 4 pts/pp
        iip_score = _clamp((avg_iip - 5.0) * 6.0 + mom * 4.0)
        weighted_num += 0.45 * iip_score
        weight_den += 0.45
        parts.append(f"IIP({iip_as_of[:7] or 'MoSPI'}) {avg_iip:+.1f}% YoY ({mom:+.1f}pp)")

    if avg_cred is not None:
        # +14% nominal credit growth is neutral baseline across expanding Indian sectors
        cred_score = _clamp((avg_cred - 14.0) * 4.5)
        weighted_num += 0.30 * cred_score
        weight_den += 0.30
        parts.append(f"RBI Credit({rbi_as_of[:7] or 'RBI'}) {avg_cred:+.1f}% YoY")

    if fpi_pct is not None and sum_fpi is not None:
        # +-5% of sector AUC over 90d saturates at +-100
        fpi_score = _clamp(fpi_pct * 20.0)
        weighted_num += 0.25 * fpi_score
        weight_den += 0.25
        parts.append(f"NSDL FPI 90d({fpi_as_of or 'NSDL'}) ₹{sum_fpi:+,.0f} Cr ({fpi_pct:+.1f}% AUC)")

    if avg_cga_delta is not None:
        # +1pp faster than COPPY pace ~ +4 pts execution boost
        cga_score = _clamp(avg_cga_delta * 4.0)
        weighted_num += 0.15 * cga_score
        weight_den += 0.15
        pct_txt = f"{avg_cga_pct:.0f}% BE, " if avg_cga_pct is not None else ""
        parts.append(f"CGA({cga_as_of[:7] or 'CGA'}) {pct_txt}{avg_cga_delta:+.1f}pp vs LY")

    score = round(weighted_num / weight_den, 1) if weight_den > 0 else 0.0
    label = "CONFIRMED" if score >= 20.0 else ("DIVERGING" if score <= -15.0 else "MIXED")
    citation = f"[IndiaQuant] {' | '.join(parts)}" if parts else ""
    return SectorQuantPulse(
        key=key,
        iip_yoy_pct=avg_iip,
        iip_momentum_pp=avg_mom,
        credit_yoy_pct=avg_cred,
        fpi_90d_inr_cr=sum_fpi,
        fpi_flow_pct_auc=fpi_pct,
        cga_pace_delta_pp=avg_cga_delta,
        execution_pulse_score=score,
        pulse_label=label,
        citation=citation,
    )


def compile_sector_quant_pulses(
    raw: Mapping[str, Any] | None,
) -> tuple[dict[str, SectorQuantPulse], dict[str, SectorQuantPulse]]:
    """Compile ``(sector_pulses, sub_sector_pulses)`` from ``india_sector_quant.yaml`` dict."""
    if not isinstance(raw, Mapping) or not raw:
        return {}, {}

    fpi_as_of = str(raw.get("fpi_as_of") or "")
    iip_as_of = str(raw.get("iip_as_of") or "")
    rbi_as_of = str(raw.get("rbi_credit_as_of") or "")
    cga_as_of = str(raw.get("cga_as_of") or "")

    def _collect(bucket_field: str):
        sec_acc: dict[str, list[Any]] = defaultdict(list)
        sub_acc: dict[str, list[Any]] = defaultdict(list)
        rows = raw.get(bucket_field)
        if not isinstance(rows, Mapping):
            return sec_acc, sub_acc
        for entry in rows.values():
            if not isinstance(entry, Mapping):
                continue
            for cs in entry.get("canonical_sectors") or ():
                sec_acc[str(cs)].append(entry)
            for ss in entry.get("sub_sectors") or ():
                sub_acc[str(ss)].append(entry)
        return sec_acc, sub_acc

    fpi_sec, fpi_sub = _collect("fpi_sectors")
    iip_sec, iip_sub = _collect("iip_sectors")
    rbi_sec, rbi_sub = _collect("rbi_credit_sectors")
    cga_sec, cga_sub = _collect("cga_capex_sectors")

    def _build_map(
        f_map: Mapping[str, list[Any]],
        i_map: Mapping[str, list[Any]],
        r_map: Mapping[str, list[Any]],
        c_map: Mapping[str, list[Any]],
    ) -> dict[str, SectorQuantPulse]:
        keys = sorted(set(f_map) | set(i_map) | set(r_map) | set(c_map))
        out: dict[str, SectorQuantPulse] = {}
        for k in keys:
            iip_yoys = [v for e in i_map.get(k, ()) if (v := _num_or_none(e.get("latest_yoy_pct"))) is not None]
            iip_moms = [v for e in i_map.get(k, ()) if (v := _num_or_none(e.get("momentum_delta_pp"))) is not None]
            cred_yoys = [v for e in r_map.get(k, ()) if (v := _num_or_none(e.get("yoy_pct"))) is not None]
            fpi_flows = [v for e in f_map.get(k, ()) if (v := _num_or_none(e.get("net_90d_inr_cr"))) is not None]
            fpi_aucs = [v for e in f_map.get(k, ()) if (v := _num_or_none(e.get("auc_inr_cr"))) is not None]
            cga_deltas = [v for e in c_map.get(k, ()) if (v := _num_or_none(e.get("pace_delta_pp"))) is not None]
            cga_pcts = [v for e in c_map.get(k, ()) if (v := _num_or_none(e.get("pct_of_be"))) is not None]
            pulse = _score_bucket(
                key=k,
                iip_yoys=iip_yoys,
                iip_moms=iip_moms,
                credit_yoys=cred_yoys,
                fpi_flows=fpi_flows,
                fpi_aucs=fpi_aucs,
                cga_deltas=cga_deltas,
                cga_pcts=cga_pcts,
                fpi_as_of=fpi_as_of,
                iip_as_of=iip_as_of,
                rbi_as_of=rbi_as_of,
                cga_as_of=cga_as_of,
            )
            if pulse is not None:
                out[k] = pulse
        return out

    return (
        _build_map(fpi_sec, iip_sec, rbi_sec, cga_sec),
        _build_map(fpi_sub, iip_sub, rbi_sub, cga_sub),
    )


def load_sector_quant_pulses(
    path: Path | None,
) -> tuple[dict[str, SectorQuantPulse], dict[str, SectorQuantPulse]]:
    """Safely load ``india_sector_quant.yaml`` into canonical & sub-sector pulse dicts."""
    if path is None or not path.is_file():
        return {}, {}
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except Exception:
        return {}, {}
    return compile_sector_quant_pulses(raw)
