"""
Pilot NSE-500 equity universe & financial metric loader (Option A pilot source).

Fetches:
1. Official Nifty-500 constituent list (``ind_nifty500list.csv`` from niftyindices.com)
2. Fundamental statements & trailing/forward multiples for ``<SYMBOL>.NS`` via ``yfinance``

Normalizes everything into the exact ``company_metrics`` schema consumed by
``portfolio/grounding.py`` (``derive_company_payload_from_metrics``), so swapping
to a commercial CMOTS/Accord/EODHD feed in Phase 3 requires zero downstream changes.
"""
from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, date, datetime, timedelta
from typing import Any

from indian_portfolio_agent.acquire.http import PoliteClient

log = logging.getLogger(__name__)

NIFTY500_URL = "https://www.niftyindices.com/IndexConstituent/ind_nifty500list.csv"

_BASELINE_CLUSTERS_BY_SECTOR: dict[str, list[str]] = {
    "Manufacturing": ["china_supply", "regulatory_sensitive"],
    "Pharmaceuticals": ["us_export", "china_supply", "regulatory_sensitive"],
    "Steel & Metals": ["china_supply", "govt_capex"],
    "Energy & Power": ["govt_capex", "rate_credit", "regulatory_sensitive"],
    "Banking & Finance": ["rate_credit", "domestic_consumption", "regulatory_sensitive"],
    "Capital Markets": ["rate_credit", "regulatory_sensitive"],
    "Insurance": ["rate_credit", "domestic_consumption", "regulatory_sensitive"],
    "Housing & Real Estate": ["rate_credit", "domestic_consumption"],
    "Automotive": ["rate_credit", "china_supply", "domestic_consumption"],
    "Defence": ["govt_capex", "regulatory_sensitive"],
    "Infrastructure": ["govt_capex", "rate_credit"],
    "Water & Sanitation": ["govt_capex"],
    "Digital & IT Services": ["us_export"],
    "Textiles & Apparel": ["us_export", "china_supply"],
    "Consumer Goods": ["domestic_consumption"],
    "Food Processing": ["domestic_consumption"],
    "Media & Entertainment": ["domestic_consumption"],
    "Tourism & Hospitality": ["domestic_consumption"],
    "Oil & Gas": ["regulatory_sensitive"],
    "Telecom": ["rate_credit", "regulatory_sensitive"],
    "Healthcare": ["domestic_consumption", "regulatory_sensitive"],
    "Logistics & Transport": ["govt_capex", "domestic_consumption"],
    "Coal & Mining": ["govt_capex", "regulatory_sensitive"],
    "Aviation": ["domestic_consumption", "regulatory_sensitive"],
    "Agriculture": ["domestic_consumption"],
}


def _safe_num(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        num = float(val)
    except (TypeError, ValueError):
        return None
    if num != num or abs(num) == float("inf"):  # NaN / inf guard
        return None
    return num


def _stmt_pick(df: Any, keys: tuple[str, ...], col_idx: int = 0) -> float | None:
    """Extract numeric row from a pandas DataFrame-like financial statement."""
    if df is None:
        return None
    try:
        if getattr(df, "empty", True):
            return None
        cols = list(df.columns)
        if col_idx >= len(cols):
            return None
        col = cols[col_idx]
        idx_map = {str(i).strip().lower(): i for i in df.index}
        for key in keys:
            match = idx_map.get(key.lower())
            if match is not None:
                val = _safe_num(df.loc[match, col])
                if val is not None:
                    return val
    except Exception:
        return None
    return None


def _yoy_from_quarterly(df: Any, keys: tuple[str, ...]) -> float | None:
    """Compute YoY % comparing latest quarter vs 4 quarters prior."""
    if df is None:
        return None
    try:
        cols = list(df.columns)
        if len(cols) < 5:
            return None
        cur = _stmt_pick(df, keys, 0)
        prev = _stmt_pick(df, keys, 4)
        if cur is None or prev is None or prev <= 0:
            return None
        return round((cur / prev - 1.0) * 100.0, 2)
    except Exception:
        return None


_FX_FALLBACK_TO_INR: dict[str, float] = {
    "INR": 1.0,
    "USD": 89.0,
    "EUR": 93.0,
    "GBP": 112.0,
}


def _parse_col_date(col: Any) -> str:
    try:
        if hasattr(col, "strftime"):
            return col.strftime("%Y-%m-%d")
    except Exception:
        pass
    return str(col)[:10]


def _pub_lag_date(period_end: str, lag_days: int) -> str:
    try:
        d = date.fromisoformat(period_end[:10])
        return (d + timedelta(days=lag_days)).isoformat()
    except ValueError:
        return period_end


def extract_history_from_yfinance_data(
    *,
    income_stmt: Any = None,
    quarterly_income_stmt: Any = None,
    balance_sheet: Any = None,
    cashflow: Any = None,
    price_history: Any = None,
    fx_mult: float = 1.0,
    as_of_date: str | None = None,
) -> list[dict[str, Any]]:
    """Extract multi-period quarterly, annual, and 50/200 DMA series for backtesting."""
    rev_keys = ("Total Revenue", "Operating Revenue")
    ebitda_keys = ("EBITDA", "Normalized EBITDA", "Operating Income")
    ebit_keys = ("EBIT", "Operating Income")
    pat_keys = ("Net Income", "Net Income Common Stockholders")
    records: list[dict[str, Any]] = []

    # 1. Quarterly series (up to all available quarters in Yahoo DF)
    if quarterly_income_stmt is not None and not getattr(quarterly_income_stmt, "empty", True):
        q_cols = list(quarterly_income_stmt.columns)
        for idx, col in enumerate(q_cols):
            p_end = _parse_col_date(col)
            rev = _stmt_pick(quarterly_income_stmt, rev_keys, idx)
            ebitda = _stmt_pick(quarterly_income_stmt, ebitda_keys, idx)
            pat = _stmt_pick(quarterly_income_stmt, pat_keys, idx)
            margin = round((ebitda / rev) * 100.0, 2) if (ebitda is not None and rev and rev > 0) else None

            rev_g = None
            eb_g = None
            margin_delta = None
            if idx + 4 < len(q_cols):
                rev_p = _stmt_pick(quarterly_income_stmt, rev_keys, idx + 4)
                eb_p = _stmt_pick(quarterly_income_stmt, ebitda_keys, idx + 4)
                if rev is not None and rev_p and rev_p > 0:
                    rev_g = round((rev / rev_p - 1.0) * 100.0, 2)
                if ebitda is not None and eb_p and eb_p > 0:
                    eb_g = round((ebitda / eb_p - 1.0) * 100.0, 2)
                if margin is not None and eb_p is not None and rev_p and rev_p > 0:
                    prev_m = (eb_p / rev_p) * 100.0
                    margin_delta = round((margin - prev_m) * 100.0, 0)

            metrics = {
                k: v
                for k, v in {
                    "revenue_inr_cr": round((rev * fx_mult) / 1e7, 2) if rev is not None else None,
                    "ebitda_inr_cr": round((ebitda * fx_mult) / 1e7, 2) if ebitda is not None else None,
                    "pat_inr_cr": round((pat * fx_mult) / 1e7, 2) if pat is not None else None,
                    "ebitda_margin_pct": margin,
                    "rev_growth_yoy_pct": rev_g,
                    "ebitda_growth_yoy_pct": eb_g,
                    "margin_delta_yoy_bps": margin_delta,
                }.items()
                if v is not None
            }
            if metrics:
                records.append({
                    "period_type": "quarterly",
                    "period_end": p_end,
                    "published_at": _pub_lag_date(p_end, 45),
                    "metrics": metrics,
                })

    # 2. Annual multi-year series (align columns across IS / BS / CF by period year)
    if income_stmt is not None and not getattr(income_stmt, "empty", True):
        bs_by_yr = (
            {_parse_col_date(c)[:4]: i for i, c in enumerate(balance_sheet.columns)}
            if balance_sheet is not None and not getattr(balance_sheet, "empty", True)
            else {}
        )
        cf_by_yr = (
            {_parse_col_date(c)[:4]: i for i, c in enumerate(cashflow.columns)}
            if cashflow is not None and not getattr(cashflow, "empty", True)
            else {}
        )
        for idx, col in enumerate(income_stmt.columns):
            p_end = _parse_col_date(col)
            yr = p_end[:4]
            bs_i = bs_by_yr.get(yr)
            cf_i = cf_by_yr.get(yr)

            rev = _stmt_pick(income_stmt, rev_keys, idx)
            ebitda = _stmt_pick(income_stmt, ebitda_keys, idx)
            ebit = _stmt_pick(income_stmt, ebit_keys, idx)
            pat = _stmt_pick(income_stmt, pat_keys, idx)
            interest = _stmt_pick(income_stmt, ("Interest Expense", "Interest Expense Non Operating"), idx)

            cfo = _stmt_pick(cashflow, ("Operating Cash Flow", "Cash Flow From Continuing Operating Activities"), cf_i) if cf_i is not None else None
            capex = _stmt_pick(cashflow, ("Capital Expenditure",), cf_i) if cf_i is not None else None
            fcf = _stmt_pick(cashflow, ("Free Cash Flow",), cf_i) if cf_i is not None else None
            if fcf is None and cfo is not None and capex is not None:
                fcf = cfo - abs(capex)

            tot_assets = _stmt_pick(balance_sheet, ("Total Assets",), bs_i) if bs_i is not None else None
            curr_liab = _stmt_pick(balance_sheet, ("Current Liabilities",), bs_i) if bs_i is not None else None
            eq = _stmt_pick(balance_sheet, ("Stockholders Equity", "Common Stock Equity", "Total Equity Gross Minority Interest"), bs_i) if bs_i is not None else None
            debt = _stmt_pick(balance_sheet, ("Total Debt", "Long Term Debt And Capital Lease Obligation"), bs_i) if bs_i is not None else None
            cash = _stmt_pick(balance_sheet, ("Cash And Cash Equivalents", "Cash Cash Equivalents And Short Term Investments"), bs_i) if bs_i is not None else None
            ar = _stmt_pick(balance_sheet, ("Accounts Receivable", "Receivables"), bs_i) if bs_i is not None else None
            inv = (_stmt_pick(balance_sheet, ("Inventory",), bs_i) or 0.0) if bs_i is not None else 0.0
            ap = (_stmt_pick(balance_sheet, ("Accounts Payable", "Payables"), bs_i) or 0.0) if bs_i is not None else 0.0

            cap_emp = None
            if tot_assets is not None and curr_liab is not None and (tot_assets - curr_liab) > 0:
                cap_emp = tot_assets - curr_liab
            elif eq is not None and (eq + (debt or 0.0)) > 0:
                cap_emp = eq + (debt or 0.0)

            ebitda_cr = round((ebitda * fx_mult) / 1e7, 2) if ebitda is not None else None
            net_debt_cr = round(((debt - (cash or 0.0)) * fx_mult) / 1e7, 2) if debt is not None else None
            metrics = {
                k: v
                for k, v in {
                    "revenue_inr_cr": round((rev * fx_mult) / 1e7, 2) if rev is not None else None,
                    "ebitda_inr_cr": ebitda_cr,
                    "pat_inr_cr": round((pat * fx_mult) / 1e7, 2) if pat is not None else None,
                    "cfo_inr_cr": round((cfo * fx_mult) / 1e7, 2) if cfo is not None else None,
                    "capex_inr_cr": round((abs(capex) * fx_mult) / 1e7, 2) if capex is not None else None,
                    "fcf_inr_cr": round((fcf * fx_mult) / 1e7, 2) if fcf is not None else None,
                    "roce_pct": round((ebit / cap_emp) * 100.0, 2) if (ebit is not None and cap_emp) else None,
                    "ebitda_margin_pct": round((ebitda / rev) * 100.0, 2) if (ebitda is not None and rev and rev > 0) else None,
                    "debt_to_equity": round(debt / eq, 2) if (debt is not None and eq and eq > 0) else None,
                    "net_debt_to_ebitda": round(net_debt_cr / ebitda_cr, 2) if (net_debt_cr is not None and ebitda_cr and ebitda_cr > 0) else None,
                    "interest_coverage": round(ebit / abs(interest), 2) if (ebit is not None and interest is not None and abs(interest) > 0) else None,
                    "capex_to_revenue_pct": round((abs(capex) / rev) * 100.0, 2) if (capex is not None and rev and rev > 0) else None,
                    "capex_to_cfo_ratio": round(abs(capex) / cfo, 2) if (capex is not None and cfo and cfo > 0) else None,
                    "asset_turnover": round(rev / cap_emp, 2) if (rev is not None and cap_emp and cap_emp > 0) else None,
                    "wc_days": round(max(0.0, (ar + inv - ap) / rev * 365.0), 1) if (rev and rev > 0 and ar is not None) else None,
                }.items()
                if v is not None
            }
            if metrics:
                records.append({
                    "period_type": "annual",
                    "period_end": p_end,
                    "published_at": _pub_lag_date(p_end, 60),
                    "metrics": metrics,
                })

    # 3. Technical price-DMA record (50 DMA, 200 DMA, 52W drawdown)
    if price_history is not None and not getattr(price_history, "empty", True):
        try:
            closes = [float(x) for x in price_history["Close"].dropna().tolist()]
            if len(closes) >= 50:
                latest_c = closes[-1]
                dma50 = sum(closes[-50:]) / 50.0
                dma200 = (sum(closes[-200:]) / 200.0) if len(closes) >= 200 else (sum(closes) / len(closes))
                hi_52w = max(closes[-252:]) if len(closes) >= 50 else max(closes)
                p_end = _parse_col_date(price_history.index[-1]) if len(price_history.index) else (as_of_date or datetime.now(UTC).date().isoformat())
                records.append({
                    "period_type": "technical",
                    "period_end": p_end,
                    "published_at": p_end,
                    "metrics": {
                        "close_price": round(latest_c, 2),
                        "dma_50": round(dma50, 2),
                        "dma_200": round(dma200, 2),
                        "price_vs_50dma_pct": round((latest_c / dma50 - 1.0) * 100.0, 2) if dma50 > 0 else None,
                        "price_vs_200dma_pct": round((latest_c / dma200 - 1.0) * 100.0, 2) if dma200 > 0 else None,
                        "dma_50_vs_200_pct": round((dma50 / dma200 - 1.0) * 100.0, 2) if dma200 > 0 else None,
                        "drawdown_52w_pct": round((latest_c / hi_52w - 1.0) * 100.0, 2) if hi_52w > 0 else None,
                    },
                })
        except Exception as exc:
            log.debug("Failed computing price DMA history: %s", exc)

    return records


def extract_metrics_from_yfinance_data(
    *,
    isin: str,
    symbol: str,
    name: str,
    sector: str,
    archetype: str,
    info: dict[str, Any],
    income_stmt: Any = None,
    quarterly_income_stmt: Any = None,
    balance_sheet: Any = None,
    cashflow: Any = None,
    price_history: Any = None,
    as_of_date: str | None = None,
    usd_inr: float | None = None,
) -> dict[str, Any]:
    """Normalize Yahoo Finance ticker statements + info into ``company_metrics`` format."""
    today = as_of_date or datetime.now(UTC).date().isoformat()
    rev_keys = ("Total Revenue", "Operating Revenue")
    ebitda_keys = ("EBITDA", "Normalized EBITDA", "Operating Income")
    ebit_keys = ("EBIT", "Operating Income")
    pat_keys = ("Net Income", "Net Income Common Stockholders")

    quote_ccy = str(info.get("currency") or "INR").strip().upper()
    fin_ccy = str(info.get("financialCurrency") or quote_ccy).strip().upper()
    fx_mult = 1.0
    if fin_ccy != quote_ccy:
        if fin_ccy == "USD" and quote_ccy == "INR" and usd_inr is not None and usd_inr > 0:
            fx_mult = float(usd_inr)
        else:
            fx_mult = _FX_FALLBACK_TO_INR.get(fin_ccy, 1.0) / _FX_FALLBACK_TO_INR.get(quote_ccy, 1.0)

    # Growth metrics (prefer quarterly YoY -> annual YoY -> info ratio)
    rev_g = _yoy_from_quarterly(quarterly_income_stmt, rev_keys)
    if rev_g is None:
        r0, r1 = _stmt_pick(income_stmt, rev_keys, 0), _stmt_pick(income_stmt, rev_keys, 1)
        if r0 is not None and r1 is not None and r1 > 0:
            rev_g = round((r0 / r1 - 1.0) * 100.0, 2)
    if rev_g is None:
        ig = _safe_num(info.get("revenueGrowth"))
        if ig is not None:
            rev_g = round(ig * 100.0, 2)

    ebitda_g = _yoy_from_quarterly(quarterly_income_stmt, ebitda_keys)
    if ebitda_g is None:
        e0, e1 = _stmt_pick(income_stmt, ebitda_keys, 0), _stmt_pick(income_stmt, ebitda_keys, 1)
        if e0 is not None and e1 is not None and e1 > 0:
            ebitda_g = round((e0 / e1 - 1.0) * 100.0, 2)

    pat_g = _yoy_from_quarterly(quarterly_income_stmt, pat_keys)
    if pat_g is None:
        p0, p1 = _stmt_pick(income_stmt, pat_keys, 0), _stmt_pick(income_stmt, pat_keys, 1)
        if p0 is not None and p1 is not None and p1 > 0:
            pat_g = round((p0 / p1 - 1.0) * 100.0, 2)
    if pat_g is None:
        eg = _safe_num(info.get("earningsGrowth"))
        if eg is not None:
            pat_g = round(eg * 100.0, 2)

    # Cash flows, Capex & EBITDA (convert INR -> INR Cr)
    cfo_raw = _stmt_pick(cashflow, ("Operating Cash Flow", "Cash Flow From Continuing Operating Activities"), 0)
    capex_raw = _stmt_pick(cashflow, ("Capital Expenditure",), 0)
    fcf_raw = _stmt_pick(cashflow, ("Free Cash Flow",), 0)
    if fcf_raw is None and cfo_raw is not None and capex_raw is not None:
        fcf_raw = cfo_raw - abs(capex_raw)
    ebitda_raw = _stmt_pick(income_stmt, ebitda_keys, 0) or _safe_num(info.get("ebitda"))
    pat_raw = _stmt_pick(income_stmt, pat_keys, 0)

    cfo_cr = round((cfo_raw * fx_mult) / 1e7, 2) if cfo_raw is not None else None
    fcf_cr = round((fcf_raw * fx_mult) / 1e7, 2) if fcf_raw is not None else None
    ebitda_cr = round((ebitda_raw * fx_mult) / 1e7, 2) if ebitda_raw is not None else None
    capex_cr = round((abs(capex_raw) * fx_mult) / 1e7, 2) if capex_raw is not None else None

    # Leverage & Coverage: Debt/Equity, Net Debt/EBITDA, Interest Coverage
    ebit_raw = _stmt_pick(income_stmt, ebit_keys, 0)
    tot_assets = _stmt_pick(balance_sheet, ("Total Assets",), 0)
    curr_liab = _stmt_pick(balance_sheet, ("Current Liabilities",), 0)
    eq_raw = _stmt_pick(balance_sheet, ("Stockholders Equity", "Common Stock Equity", "Total Equity Gross Minority Interest"), 0)
    debt_raw = _stmt_pick(balance_sheet, ("Total Debt", "Long Term Debt And Capital Lease Obligation"), 0)
    if debt_raw is None:
        info_debt = _safe_num(info.get("totalDebt"))
        debt_raw = (info_debt / fx_mult) if info_debt is not None and fx_mult > 0 else None
    cash_raw = _stmt_pick(
        balance_sheet,
        ("Cash And Cash Equivalents", "Cash Cash Equivalents And Short Term Investments"),
        0,
    )
    if cash_raw is None:
        info_cash = _safe_num(info.get("totalCash"))
        cash_raw = (info_cash / fx_mult) if info_cash is not None and fx_mult > 0 else None

    debt_to_equity: float | None = None
    if debt_raw is not None and eq_raw is not None and eq_raw > 0:
        debt_to_equity = round(debt_raw / eq_raw, 2)
    else:
        info_dte = _safe_num(info.get("debtToEquity"))
        if info_dte is not None:
            debt_to_equity = round(info_dte / 100.0, 2)

    net_debt_cr: float | None = None
    if debt_raw is not None:
        net_debt_cr = round(((debt_raw - (cash_raw or 0.0)) * fx_mult) / 1e7, 2)

    net_debt_to_ebitda = (
        round(net_debt_cr / ebitda_cr, 2)
        if (net_debt_cr is not None and ebitda_cr is not None and ebitda_cr > 0)
        else None
    )

    interest_raw = _stmt_pick(income_stmt, ("Interest Expense", "Interest Expense Non Operating"), 0)
    interest_coverage = (
        round(ebit_raw / abs(interest_raw), 2)
        if (ebit_raw is not None and interest_raw is not None and abs(interest_raw) > 0)
        else None
    )

    # ROCE = EBIT / (Total Assets - Current Liabilities) [or Equity + Debt]
    cap_emp: float | None = None
    if tot_assets is not None and curr_liab is not None and (tot_assets - curr_liab) > 0:
        cap_emp = tot_assets - curr_liab
    else:
        debt_val = debt_raw or 0.0
        if eq_raw is not None and (eq_raw + debt_val) > 0:
            cap_emp = eq_raw + debt_val

    roce_pct = round((ebit_raw / cap_emp) * 100.0, 2) if (ebit_raw is not None and cap_emp) else None
    roe_raw = _safe_num(info.get("returnOnEquity"))
    roe_pct = round(roe_raw * 100.0, 2) if roe_raw is not None else None
    if roce_pct is None and roe_pct is not None and archetype == "financial_nbcf_markets":
        roce_pct = roe_pct

    # Margins, Margin Trend (bps YoY), Capex Intensity & Asset Turnover
    rev_ann = _stmt_pick(income_stmt, rev_keys, 0) or _safe_num(info.get("totalRevenue"))
    ebitda_margin_pct: float | None = None
    if ebitda_raw is not None and rev_ann is not None and rev_ann > 0:
        ebitda_margin_pct = round((ebitda_raw / rev_ann) * 100.0, 2)
    else:
        em = _safe_num(info.get("ebitdaMargins"))
        if em is not None:
            ebitda_margin_pct = round(em * 100.0, 2)

    ebitda_margin_delta_bps: float | None = None
    rev_prev = _stmt_pick(income_stmt, rev_keys, 1)
    ebitda_prev = _stmt_pick(income_stmt, ebitda_keys, 1)
    if (
        ebitda_raw is not None and rev_ann is not None and rev_ann > 0
        and ebitda_prev is not None and rev_prev is not None and rev_prev > 0
    ):
        ebitda_margin_delta_bps = round(((ebitda_raw / rev_ann) - (ebitda_prev / rev_prev)) * 10_000.0, 0)

    pat_margin_pct: float | None = None
    if pat_raw is not None and rev_ann is not None and rev_ann > 0:
        pat_margin_pct = round((pat_raw / rev_ann) * 100.0, 2)
    else:
        pm = _safe_num(info.get("profitMargins"))
        if pm is not None:
            pat_margin_pct = round(pm * 100.0, 2)

    capex_to_revenue_pct = (
        round((abs(capex_raw) / rev_ann) * 100.0, 2)
        if (capex_raw is not None and rev_ann is not None and rev_ann > 0)
        else None
    )
    capex_to_cfo_ratio = (
        round(abs(capex_raw) / cfo_raw, 2)
        if (capex_raw is not None and cfo_raw is not None and cfo_raw > 0)
        else None
    )
    asset_turnover = (
        round(rev_ann / cap_emp, 2)
        if (rev_ann is not None and cap_emp is not None and cap_emp > 0)
        else None
    )

    # Working capital days
    ar = _stmt_pick(balance_sheet, ("Accounts Receivable", "Receivables"), 0)
    inv = _stmt_pick(balance_sheet, ("Inventory",), 0) or 0.0
    ap = _stmt_pick(balance_sheet, ("Accounts Payable", "Payables"), 0) or 0.0
    wc_days = None
    if rev_ann is not None and rev_ann > 0 and ar is not None:
        wc_days = round(max(0.0, (ar + inv - ap) / rev_ann * 365.0), 1)

    # Multiples (recompute EV/EBITDA cleanly when quote & financial currencies differ)
    pe_ratio = _safe_num(info.get("trailingPE"))
    fwd_pe = _safe_num(info.get("forwardPE"))
    peg_ratio = (
        round(pe_ratio / pat_g, 2)
        if (pe_ratio is not None and pe_ratio > 0 and pat_g is not None and pat_g >= 1.0)
        else None
    )
    ltm_ev_ebitda = _safe_num(info.get("enterpriseToEbitda"))
    if fin_ccy != quote_ccy:
        ev_quote = _safe_num(info.get("enterpriseValue"))
        if ev_quote is not None and ebitda_cr is not None and ebitda_cr > 0:
            ltm_ev_ebitda = round((ev_quote / 1e7) / ebitda_cr, 2)
        else:
            ltm_ev_ebitda = None
    elif ltm_ev_ebitda is not None and (ltm_ev_ebitda <= 0 or ltm_ev_ebitda > 250.0):
        # Guard corrupted ratio if Yahoo mixed units
        ev_quote = _safe_num(info.get("enterpriseValue"))
        if ev_quote is not None and ebitda_cr is not None and ebitda_cr > 0:
            ltm_ev_ebitda = round((ev_quote / 1e7) / ebitda_cr, 2)

    row: dict[str, Any] = {
        "isin": isin.strip().upper(),
        "symbol": symbol.strip().upper(),
        "name": name.strip(),
        "sector": sector,
        "archetype": archetype,
        "as_of_date": today,
        "rev_growth_yoy_pct": rev_g,
        "ebitda_growth_yoy_pct": ebitda_g,
        "pat_growth_yoy_pct": pat_g,
        "roce_pct": roce_pct,
        "roe_pct": roe_pct,
        "cfo_inr_cr": cfo_cr,
        "ebitda_inr_cr": ebitda_cr,
        "fcf_inr_cr": fcf_cr,
        "capex_inr_cr": capex_cr,
        "capex_to_revenue_pct": capex_to_revenue_pct,
        "capex_to_cfo_ratio": capex_to_cfo_ratio,
        "asset_turnover": asset_turnover,
        "ebitda_margin_pct": ebitda_margin_pct,
        "ebitda_margin_delta_bps": ebitda_margin_delta_bps,
        "pat_margin_pct": pat_margin_pct,
        "debt_to_equity": debt_to_equity,
        "net_debt_to_ebitda": net_debt_to_ebitda,
        "interest_coverage": interest_coverage,
        "wc_days": wc_days,
        "pe_ratio": round(pe_ratio, 2) if pe_ratio is not None else None,
        "fwd_pe_ratio": round(fwd_pe, 2) if fwd_pe is not None else None,
        "peg_ratio": peg_ratio,
        "ltm_ev_ebitda": round(ltm_ev_ebitda, 2) if ltm_ev_ebitda is not None else None,
        "macro_clusters": "|".join(_BASELINE_CLUSTERS_BY_SECTOR.get(sector, ["domestic_consumption"])),
        "summary": (
            f"Automated Yahoo Finance (.NS) baseline financials for {name} "
            f"(sector={sector}, archetype={archetype})."
        ),
    }
    history_records = extract_history_from_yfinance_data(
        income_stmt=income_stmt,
        quarterly_income_stmt=quarterly_income_stmt,
        balance_sheet=balance_sheet,
        cashflow=cashflow,
        price_history=price_history,
        fx_mult=fx_mult,
        as_of_date=today,
    )
    cleaned = {k: v for k, v in row.items() if v is not None}
    if history_records:
        cleaned["history_records"] = history_records
    return cleaned


def fetch_nifty500_csv_bytes(*, client: PoliteClient | None = None, url: str = NIFTY500_URL) -> bytes:
    http = client or PoliteClient(min_delay=0.5, timeout=30)
    return http.get_text(url).encode("utf-8")


def fetch_batch_yfinance_metrics(
    entries: list[dict[str, str]],
    *,
    max_workers: int = 8,
    as_of_date: str | None = None,
    usd_inr: float | None = None,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Fetch financial metrics concurrently for NSE symbols via ``yfinance``."""
    import yfinance as yf

    today = as_of_date or datetime.now(UTC).date().isoformat()
    results: list[dict[str, Any]] = []
    failed_symbols: list[str] = []

    def _one(entry: dict[str, str]) -> dict[str, Any]:
        sym = entry["symbol"].strip().upper()
        ticker = yf.Ticker(f"{sym}.NS")
        info = dict(ticker.info or {})
        try:
            hist_df = ticker.history(period="1y")
        except Exception:
            hist_df = None
        return extract_metrics_from_yfinance_data(
            isin=entry["isin"],
            symbol=sym,
            name=entry["name"],
            sector=entry["canonical_sector"],
            archetype=entry["archetype"],
            info=info,
            income_stmt=ticker.income_stmt,
            quarterly_income_stmt=ticker.quarterly_income_stmt,
            balance_sheet=ticker.balance_sheet,
            cashflow=ticker.cashflow,
            price_history=hist_df,
            as_of_date=today,
            usd_inr=usd_inr,
        )

    valid = [e for e in entries if e.get("symbol") and not e["isin"].startswith("INF")]
    with ThreadPoolExecutor(max_workers=max(1, min(max_workers, len(valid) or 1))) as pool:
        futs = {pool.submit(_one, entry): entry for entry in valid}
        for fut in as_completed(futs):
            entry = futs[fut]
            try:
                row = fut.result()
                # Require at least one fundamental signal so empty shell responses don't pollute DB
                if any(row.get(k) is not None for k in ("rev_growth_yoy_pct", "roce_pct", "roe_pct", "pe_ratio", "cfo_inr_cr")):
                    results.append(row)
                else:
                    failed_symbols.append(entry.get("symbol") or entry["isin"])
            except Exception as exc:
                log.warning("yfinance fetch failed for %s: %s", entry.get("symbol"), exc)
                failed_symbols.append(entry.get("symbol") or entry["isin"])

    return results, sorted(failed_symbols)
