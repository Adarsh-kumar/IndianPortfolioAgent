"""
Deterministic parsers and score builders for grounded company financials & macro series.
Pure Python, no DB or web imports.

Both indexed CSV imports and web-extracted raw numeric facts flow through
``derive_company_payload_from_metrics`` so LLMs never assign 0-3 scores by hand.
"""
from __future__ import annotations

import csv
import io
import json
from collections.abc import Mapping
from typing import Any

from indian_portfolio_agent.analysis.company_scorecard import (
    MACRO_CLUSTERS,
    apply_company_scorecard,
    default_archetype_for_sector,
    normalize_archetype,
)


def _opt_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    text = str(val).strip().replace(",", "").replace("%", "")
    if not text or text in {"-", "--", "N/A", "null", "None"}:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def _opt_int(val: Any) -> int | None:
    num = _opt_float(val)
    return int(round(num)) if num is not None else None


def derive_company_payload_from_metrics(
    row: dict[str, Any],
    *,
    provenance: str = "indexed",
) -> dict[str, Any]:
    """Convert raw financial figures into a cited company scorecard payload."""
    isin = str(row.get("isin") or "").strip().upper()
    name = str(row.get("name") or isin).strip()
    sector = str(row.get("sector") or "Unmapped").strip()
    archetype = normalize_archetype(row.get("archetype") or default_archetype_for_sector(sector))

    rev_g = _opt_float(row.get("rev_growth_yoy_pct"))
    ebitda_g = _opt_float(row.get("ebitda_growth_yoy_pct"))
    pat_g = _opt_float(row.get("pat_growth_yoy_pct"))
    roce = _opt_float(row.get("roce_pct"))
    roe = _opt_float(row.get("roe_pct"))
    cfo = _opt_float(row.get("cfo_inr_cr"))
    ebitda = _opt_float(row.get("ebitda_inr_cr"))
    fcf = _opt_float(row.get("fcf_inr_cr"))
    wc_days = _opt_float(row.get("wc_days"))
    gnpa = _opt_float(row.get("gnpa_pct"))
    ltm_ev = _opt_float(row.get("ltm_ev_ebitda"))
    fwd_ev = _opt_float(row.get("fwd_ev_ebitda"))
    pe = _opt_float(row.get("pe_ratio"))
    fwd_pe = _opt_float(row.get("fwd_pe_ratio"))
    peg = _opt_float(row.get("peg_ratio"))
    if peg is None and pe is not None and pe > 0 and pat_g is not None and pat_g >= 1.0:
        peg = round(pe / pat_g, 2)
    capex_cr = _opt_float(row.get("capex_inr_cr"))
    capex_rev_pct = _opt_float(row.get("capex_to_revenue_pct"))
    capex_cfo = _opt_float(row.get("capex_to_cfo_ratio"))
    if capex_cfo is None and capex_cr is not None and cfo is not None and cfo > 0:
        capex_cfo = round(capex_cr / cfo, 2)
    ob_to_bill = _opt_float(row.get("order_book_to_bill"))

    # 1. Execution growth (0..3) — pure numeric thresholds
    primary_g = ebitda_g if ebitda_g is not None else (pat_g if archetype == "financial_nbcf_markets" else rev_g)
    if primary_g is None:
        primary_g = rev_g
    if primary_g is None:
        e_score, e_ev = 1, "No YoY growth provided"
    elif primary_g >= 25.0 and (rev_g is None or rev_g >= 15.0):
        e_score, e_ev = 3, f"Rev {rev_g if rev_g is not None else '?'}% / Op-PAT {primary_g:.1f}% YoY"
    elif primary_g >= 15.0 and (rev_g is None or rev_g >= 10.0):
        e_score, e_ev = 2, f"Rev {rev_g if rev_g is not None else '?'}% / Op-PAT {primary_g:.1f}% YoY"
    elif primary_g >= 0.0:
        e_score, e_ev = 1, f"Modest growth: Rev {rev_g if rev_g is not None else '?'}% / Op-PAT {primary_g:.1f}% YoY"
    else:
        e_score, e_ev = 0, f"Contracting: Rev {rev_g if rev_g is not None else '?'}% / Op-PAT {primary_g:.1f}% YoY"

    # 2. Cash conversion / asset quality (0..3)
    if archetype == "financial_nbcf_markets" and gnpa is not None:
        if gnpa <= 1.5:
            c_score, c_ev = 3, f"Clean book: GNPA {gnpa:.2f}%"
        elif gnpa <= 3.0:
            c_score, c_ev = 2, f"Manageable asset quality: GNPA {gnpa:.2f}%"
        elif gnpa <= 5.0:
            c_score, c_ev = 1, f"Elevated credit stress: GNPA {gnpa:.2f}%"
        else:
            c_score, c_ev = 0, f"High asset stress: GNPA {gnpa:.2f}%"
    elif archetype == "financial_nbcf_markets" and roe is not None and (cfo is None or cfo < 0):
        # Negative CFO in NBFC/broker statements reflects loan/margin deployment; use ROE when GNPA is absent
        c_score = 3 if roe >= 16.0 else (2 if roe >= 12.0 else 1)
        c_ev = f"Financials ROE {roe:.1f}% (no GNPA reported; lending cash flow excluded)"
    else:
        cfo_ratio = (cfo / ebitda) if (cfo is not None and ebitda and ebitda > 0) else None
        if cfo is not None and cfo < 0:
            c_score, c_ev = 0, f"Negative CFO ₹{cfo:,.1f} Cr (WC {wc_days if wc_days is not None else '?'}d)"
        elif wc_days is not None and wc_days > 250:
            c_score, c_ev = 0, f"Stretched working capital {wc_days:.0f} days (CFO ₹{cfo if cfo is not None else '?'} Cr)"
        elif (wc_days is not None and wc_days > 150) or (
            cfo_ratio is not None
            and (cfo_ratio < 0.35 or (cfo_ratio < 0.5 and (fcf is None or fcf <= 0)))
        ):
            c_score, c_ev = 1, (
                f"WC {wc_days if wc_days is not None else '?'}d, CFO/EBITDA {cfo_ratio:.2f}"
                if cfo_ratio is not None else f"WC {wc_days:.0f}d"
            )
        elif cfo is not None:
            c_score = 3 if ((fcf is not None and fcf > 0) and (cfo_ratio is None or cfo_ratio >= 0.7)) else 2
            c_ev = (
                f"CFO ₹{cfo:,.1f} Cr"
                + (f", FCF ₹{fcf:,.1f} Cr" if fcf is not None else "")
                + (f", WC {wc_days:.0f}d" if wc_days is not None else "")
            )
        else:
            c_score, c_ev = 1, "Cash flow metrics incomplete"

    # 3. Qualification & 4. Repeatability (Top-250 cited vs Financial-Only tiered fallback)
    q_raw = _opt_int(row.get("qualification_score"))
    r_raw = _opt_int(row.get("repeatability_score"))
    eff_ro = roe if (archetype == "financial_nbcf_markets" and roe is not None) else roce

    if q_raw is not None:
        q_score = max(0, min(3, q_raw))
        q_ev = str(row.get("qualification_evidence") or "Financial/operational record").strip()
    else:
        scale_ok = (ebitda is not None and ebitda >= 500.0) or (cfo is not None and cfo >= 500.0)
        q_ok = (
            (eff_ro is not None and eff_ro >= 12.0)
            or (eff_ro is not None and eff_ro >= 10.0 and c_score >= 2 and (e_score >= 2 or scale_ok))
        )
        q_score = 2 if q_ok else 1
        q_ev = str(
            row.get("qualification_evidence")
            or "[Financial-Only] Derived from audited capital return & cash execution"
        ).strip()

    if ob_to_bill is not None and archetype == "infra_epc_psu":
        r_score = 3 if ob_to_bill >= 2.5 else (2 if ob_to_bill >= 1.5 else 1)
        r_ev = f"Order book {ob_to_bill:.1f}x annual revenue"
    elif r_raw is not None:
        r_score = max(0, min(3, r_raw))
        r_ev = str(row.get("repeatability_evidence") or "Multi-period order/margin record").strip()
    else:
        scale_ok = (ebitda is not None and ebitda >= 500.0) or (cfo is not None and cfo >= 500.0)
        if e_score == 3 and c_score >= 2:
            r_score = 3
        elif (
            e_score >= 2
            or (c_score >= 2 and eff_ro is not None and eff_ro >= 14.0)
            or (scale_ok and c_score >= 2 and eff_ro is not None and eff_ro >= 10.0 and (rev_g is None or rev_g >= 0.0))
        ):
            r_score = 2
        else:
            r_score = 1
        r_ev = str(
            row.get("repeatability_evidence")
            or "[Financial-Only] Derived from multi-period financial persistence"
        ).strip()

    enrichment_tier = (
        "cited_top250"
        if (q_raw is not None and (r_raw is not None or ob_to_bill is not None))
        else "financial_only"
    )

    # 5. GARP valuation (0..3)
    if fwd_ev is not None:
        g_score = 3 if fwd_ev < 25.0 else (2 if fwd_ev <= 34.0 else (1 if fwd_ev <= 42.0 else 0))
        g_ev = f"Forward EV/EBITDA {fwd_ev:.1f}x" + (f" (LTM {ltm_ev:.1f}x)" if ltm_ev is not None else "")
    elif ltm_ev is not None:
        g_score = 3 if ltm_ev < 30.0 else (2 if ltm_ev <= 45.0 else (1 if ltm_ev <= 65.0 else 0))
        g_ev = f"LTM EV/EBITDA {ltm_ev:.1f}x"
    elif fwd_pe is not None:
        g_score = 3 if fwd_pe < 22.0 else (2 if fwd_pe <= 35.0 else (1 if fwd_pe <= 50.0 else 0))
        g_ev = f"Forward P/E {fwd_pe:.1f}x" + (f" (TTM {pe:.1f}x)" if pe is not None else "")
    elif pe is not None:
        g_score = 3 if pe < 25.0 else (2 if pe <= 40.0 else (1 if pe <= 60.0 else 0))
        g_ev = f"TTM P/E {pe:.1f}x"
    else:
        g_score, g_ev = 1, "No EV/EBITDA or P/E multiple provided"

    # 6. Return on Capital / Equity (0..3)
    ro_label = "ROE" if archetype == "financial_nbcf_markets" else "ROCE"
    if eff_ro is None:
        ro_score, ro_ev = 1, f"{ro_label} not provided"
    elif eff_ro >= 18.0:
        ro_score, ro_ev = 3, f"{ro_label} {eff_ro:.1f}%"
    elif eff_ro >= 12.0:
        ro_score, ro_ev = 2, f"{ro_label} {eff_ro:.1f}%"
    elif eff_ro >= 8.0:
        ro_score, ro_ev = 1, f"{ro_label} {eff_ro:.1f}%"
    else:
        ro_score, ro_ev = 0, f"Low {ro_label} {eff_ro:.1f}%"

    raw_clusters = row.get("macro_clusters")
    if isinstance(raw_clusters, str):
        clusters = [c.strip().lower() for c in raw_clusters.split("|") if c.strip().lower() in MACRO_CLUSTERS]
    elif isinstance(raw_clusters, (list, tuple)):
        clusters = [str(c).strip().lower() for c in raw_clusters if str(c).strip().lower() in MACRO_CLUSTERS]
    else:
        clusters = []

    payload = {
        "isin": isin,
        "name": name,
        "sector": sector,
        "archetype": archetype,
        "as_of_date": str(row.get("as_of_date") or ""),
        "enrichment_tier": str(row.get("enrichment_tier") or enrichment_tier),
        "dimensions": {
            "execution_growth": {"score": e_score, "evidence": e_ev},
            "cash_conversion": {"score": c_score, "evidence": c_ev},
            "qualification": {"score": q_score, "evidence": q_ev},
            "repeatability": {"score": r_score, "evidence": r_ev},
            "garp_valuation": {"score": g_score, "evidence": g_ev},
            "roce_discipline": {"score": ro_score, "evidence": ro_ev},
        },
        "macro_exposure": {
            "export_revenue_pct": _opt_float(row.get("export_revenue_pct")),
            "china_input_dependence": str(row.get("china_input_dependence") or "unknown"),
            "govt_capex_reliance": str(row.get("govt_capex_reliance") or "unknown"),
            "rate_sensitive": str(row.get("rate_sensitive") or "").lower() in {"true", "1", "yes"},
            "key_regulatory_overhang": str(row.get("key_regulatory_overhang") or ""),
            "macro_clusters": clusters,
        },
        "financial_ratios": {
            "rev_growth_yoy_pct": rev_g,
            "ebitda_growth_yoy_pct": ebitda_g,
            "pat_growth_yoy_pct": pat_g,
            "roce_pct": roce,
            "roe_pct": roe,
            "ebitda_margin_pct": _opt_float(row.get("ebitda_margin_pct")),
            "ebitda_margin_delta_bps": _opt_float(row.get("ebitda_margin_delta_bps")),
            "pat_margin_pct": _opt_float(row.get("pat_margin_pct")),
            "debt_to_equity": _opt_float(row.get("debt_to_equity")),
            "net_debt_to_ebitda": _opt_float(row.get("net_debt_to_ebitda")),
            "interest_coverage": _opt_float(row.get("interest_coverage")),
            "cfo_inr_cr": cfo,
            "ebitda_inr_cr": ebitda,
            "fcf_inr_cr": fcf,
            "capex_inr_cr": capex_cr,
            "capex_to_revenue_pct": capex_rev_pct,
            "capex_to_cfo_ratio": capex_cfo,
            "asset_turnover": _opt_float(row.get("asset_turnover")),
            "wc_days": wc_days,
            "pe_ratio": pe,
            "fwd_pe_ratio": fwd_pe,
            "peg_ratio": peg,
            "ltm_ev_ebitda": ltm_ev,
            "fwd_ev_ebitda": fwd_ev,
        },
        "raw_metrics": row,
    }
    for extra_key in (
        "web_citations",
        "summary",
        "policy_promise_checks",
        "bound_policy_claims",
        "targeted_queries",
        "data_mix",
        "qualitative_verified_at",
    ):
        if extra_key in row:
            payload[extra_key] = row[extra_key]
    return apply_company_scorecard(payload, archetype=archetype, provenance=provenance)


def extract_qualitative_fields(qual_payload: Mapping[str, Any] | None) -> dict[str, Any]:
    """Normalize qualitative moat & policy-promise fields from CompanyQualitative or ResearchCache."""
    if not isinstance(qual_payload, Mapping) or not qual_payload:
        return {}
    dims = qual_payload.get("dimensions") if isinstance(qual_payload.get("dimensions"), Mapping) else {}
    q_dim = dims.get("qualification") if isinstance(dims.get("qualification"), Mapping) else {}
    r_dim = dims.get("repeatability") if isinstance(dims.get("repeatability"), Mapping) else {}
    raw = qual_payload.get("raw_metrics") if isinstance(qual_payload.get("raw_metrics"), Mapping) else {}

    out: dict[str, Any] = {}
    q_score = _opt_int(
        qual_payload.get("qualification_score")
        if qual_payload.get("qualification_score") is not None
        else (q_dim.get("score") if q_dim.get("score") is not None else raw.get("qualification_score"))
    )
    q_ev = str(
        qual_payload.get("qualification_evidence")
        or q_dim.get("evidence")
        or raw.get("qualification_evidence")
        or ""
    ).strip()
    # Ignore financial-only auto-evidence when looking for genuine qualitative citations
    if q_score is not None and "[Financial-Only]" not in q_ev:
        out["qualification_score"] = q_score
    if q_ev and "[Financial-Only]" not in q_ev:
        out["qualification_evidence"] = q_ev

    r_score = _opt_int(
        qual_payload.get("repeatability_score")
        if qual_payload.get("repeatability_score") is not None
        else (r_dim.get("score") if r_dim.get("score") is not None else raw.get("repeatability_score"))
    )
    r_ev = str(
        qual_payload.get("repeatability_evidence")
        or r_dim.get("evidence")
        or raw.get("repeatability_evidence")
        or ""
    ).strip()
    if r_score is not None and "[Financial-Only]" not in r_ev:
        out["repeatability_score"] = r_score
    if r_ev and "[Financial-Only]" not in r_ev:
        out["repeatability_evidence"] = r_ev

    ob = _opt_float(qual_payload.get("order_book_to_bill") or raw.get("order_book_to_bill"))
    if ob is not None:
        out["order_book_to_bill"] = ob

    for list_key in ("policy_promise_checks", "bound_policy_claims", "targeted_queries", "web_citations"):
        val = qual_payload.get(list_key)
        if isinstance(val, (list, tuple)) and val:
            out[list_key] = list(val)

    summary = str(qual_payload.get("summary") or raw.get("summary") or "").strip()
    if summary and "Automated Yahoo Finance" not in summary:
        out["summary"] = summary

    verified_at = str(qual_payload.get("verified_at") or qual_payload.get("qualitative_verified_at") or qual_payload.get("as_of_date") or "").strip()
    if verified_at:
        out["qualitative_verified_at"] = verified_at
    return out


def merge_company_quant_and_qual(
    quant_row: Mapping[str, Any] | None,
    qual_payload: Mapping[str, Any] | None,
    *,
    fallback_meta: Mapping[str, Any] | None = None,
    web_confidence_factor: float = 1.0,
) -> dict[str, Any]:
    """Merge quantitative audited metrics with qualitative verification without short-circuiting."""
    meta = fallback_meta or {}
    q_only = isinstance(qual_payload, Mapping) and bool(qual_payload)
    quant_present = isinstance(quant_row, Mapping) and bool(quant_row)
    qual_fields = extract_qualitative_fields(qual_payload)

    # Seed from qual raw_metrics (if any), then strictly overlay audited quantitative numbers
    base_raw: dict[str, Any] = {}
    if q_only and isinstance(qual_payload.get("raw_metrics"), Mapping):
        base_raw.update(dict(qual_payload["raw_metrics"]))
    if quant_present:
        for k, v in quant_row.items():
            if v not in (None, "", "None"):
                base_raw[k] = v

    for meta_key in ("isin", "name", "sector", "sub_sector", "value_chain_role", "archetype", "as_of_date"):
        if not base_raw.get(meta_key):
            val = meta.get(meta_key) or (qual_payload.get(meta_key) if q_only else "")
            if val:
                base_raw[meta_key] = val

    # Overlay extracted qualitative moat/promise evidence on top of numeric metrics
    base_raw.update(qual_fields)
    if qual_fields and quant_present:
        data_mix = "mixed"
        prov = "indexed"
        conf_factor = 1.0
    elif quant_present:
        data_mix = "indexed"
        prov = "indexed"
        conf_factor = 1.0
    else:
        data_mix = "web"
        prov = "web"
        conf_factor = web_confidence_factor

    base_raw["data_mix"] = data_mix

    if not quant_present and q_only and "dimensions" in qual_payload and not isinstance(qual_payload.get("raw_metrics"), Mapping):
        # Legacy qualitative-only cached scorecard lacking raw_metrics
        arch = normalize_archetype(base_raw.get("archetype") or default_archetype_for_sector(str(base_raw.get("sector") or "")))
        scored = apply_company_scorecard(
            {**dict(qual_payload), "data_mix": data_mix},
            archetype=arch,
            provenance=prov,
            web_confidence_factor=conf_factor,
        )
    else:
        scored = derive_company_payload_from_metrics(base_raw, provenance=prov)
        if conf_factor != 1.0:
            scored = apply_company_scorecard(
                scored,
                archetype=scored.get("archetype"),
                provenance=prov,
                web_confidence_factor=conf_factor,
            )

    for copy_key in ("sub_sector", "value_chain_role"):
        if base_raw.get(copy_key) and not scored.get(copy_key):
            scored[copy_key] = base_raw[copy_key]
    return scored


def parse_company_metrics_upload(raw_bytes: bytes, filename: str = "") -> list[dict[str, Any]]:
    """Parse JSON or CSV bytes of company financials into normalised rows."""
    text = raw_bytes.decode("utf-8-sig").strip()
    if not text:
        raise ValueError("Empty company metrics payload.")
    if filename.lower().endswith(".json") or text.startswith("[") or text.startswith("{"):
        parsed = json.loads(text)
        rows = parsed.get("rows", parsed) if isinstance(parsed, dict) else parsed
        if not isinstance(rows, list):
            raise ValueError("Expected a JSON list of company metric rows.")
        out = [dict(r) for r in rows if isinstance(r, dict) and r.get("isin")]
    else:
        reader = csv.DictReader(io.StringIO(text))
        out = [{k.strip(): v for k, v in row.items() if k} for row in reader if row.get("isin")]
    if not out:
        raise ValueError("No valid company rows with an 'isin' field were found.")
    for r in out:
        r["isin"] = str(r["isin"]).strip().upper()
    return out


def parse_company_history_upload(raw_bytes: bytes, filename: str = "") -> list[dict[str, Any]]:
    """Parse multi-period JSON or CSV rows (`isin, period_type, period_end, ...`) for backtesting."""
    text = raw_bytes.decode("utf-8-sig").strip()
    if not text:
        raise ValueError("Empty company history payload.")
    if filename.lower().endswith(".json") or text.startswith("[") or text.startswith("{"):
        parsed = json.loads(text)
        rows = parsed.get("rows", parsed) if isinstance(parsed, dict) else parsed
        if not isinstance(rows, list):
            raise ValueError("Expected a JSON list of historical metric rows.")
        raw_rows = [dict(r) for r in rows if isinstance(r, dict)]
    else:
        reader = csv.DictReader(io.StringIO(text))
        raw_rows = [{k.strip(): v for k, v in row.items() if k} for row in reader]

    valid: list[dict[str, Any]] = []
    for r in raw_rows:
        isin = str(r.get("isin") or "").strip().upper()
        p_type = str(r.get("period_type") or "").strip().lower()
        p_end = str(r.get("period_end") or "").strip()
        if not isin or p_type not in {"quarterly", "annual", "technical"} or not p_end:
            continue
        metrics = dict(r.get("metrics") or r)
        for meta_k in ("isin", "period_type", "period_end", "published_at", "source", "metrics"):
            metrics.pop(meta_k, None)
        valid.append({
            "isin": isin,
            "period_type": p_type,
            "period_end": p_end,
            "published_at": str(r.get("published_at") or p_end).strip(),
            "source": str(r.get("source") or "csv_import").strip(),
            "metrics": metrics,
        })
    if not valid:
        raise ValueError("No valid historical rows found (require isin, period_type, period_end).")
    return valid


def parse_macro_indicators_upload(raw_bytes: bytes, filename: str = "") -> list[dict[str, Any]]:
    """Parse JSON or CSV bytes of macro indicators (series_id, market, obs_date, value)."""
    text = raw_bytes.decode("utf-8-sig").strip()
    if not text:
        raise ValueError("Empty macro indicators payload.")
    if filename.lower().endswith(".json") or text.startswith("[") or text.startswith("{"):
        parsed = json.loads(text)
        rows = parsed.get("rows", parsed) if isinstance(parsed, dict) else parsed
        if not isinstance(rows, list):
            raise ValueError("Expected a JSON list of macro indicator rows.")
        raw_rows = [dict(r) for r in rows if isinstance(r, dict)]
    else:
        reader = csv.DictReader(io.StringIO(text))
        raw_rows = [{k.strip(): v for k, v in row.items() if k} for row in reader]

    valid: list[dict[str, Any]] = []
    for r in raw_rows:
        sid = str(r.get("series_id") or "").strip()
        obs_date = str(r.get("obs_date") or "").strip()
        val = _opt_float(r.get("value"))
        if not sid or not obs_date or val is None:
            continue
        valid.append({
            "series_id": sid,
            "market": str(r.get("market") or "IN").strip().upper(),
            "obs_date": obs_date,
            "published_at": str(r.get("published_at") or obs_date).strip(),
            "value": val,
            "unit": str(r.get("unit") or "").strip(),
            "source": str(r.get("source") or "csv_import").strip(),
        })
    if not valid:
        raise ValueError("No valid macro indicator rows (require series_id, obs_date, value).")
    return valid
