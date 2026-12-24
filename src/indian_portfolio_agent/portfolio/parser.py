"""
Parser for the Groww holdings statement (.xlsx).

Deliberately plain code with no LLM: portfolio numbers must be exactly what the
broker reported. Values are read as-is from the sheet and never recomputed;
``warnings`` only *reports* where the statement's own figures disagree with each
other, so a misread column is visible instead of silently flowing into advice.

The statement has client-identifying rows (name, client code) above the table.
They are never read into the result, so they cannot end up in the database.
"""
from __future__ import annotations

import io
import re
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path

from openpyxl import load_workbook

_ISIN_RE = re.compile(r"^IN[A-Z0-9]{10}$")

# How far down to look for the table header before giving up.
_HEADER_SCAN_ROWS = 60

# Canonical field -> accepted header spellings (compared after normalisation).
_COLUMNS: dict[str, tuple[str, ...]] = {
    "name": ("stock name", "company name", "name", "scrip name", "security name"),
    "isin": ("isin",),
    "quantity": ("quantity", "qty", "quantity available"),
    "avg_buy_price": ("average buy price", "avg buy price", "avg price", "average price"),
    "buy_value": ("buy value", "invested value", "total buy value"),
    "closing_price": ("closing price", "ltp", "close price", "market price"),
    "closing_value": ("closing value", "current value", "market value"),
    "unrealised_pnl": ("unrealised p&l", "unrealized p&l", "unrealised pnl", "unrealized pnl"),
}
_REQUIRED = ("isin", "quantity", "avg_buy_price", "closing_price")

# The statement's own figures may differ by rounding; beyond this we warn.
_TOLERANCE_ABS = 1.0
_TOLERANCE_REL = 0.001

_AS_ON_RE = re.compile(r"as\s+(?:on|of)\s+(\d{1,2})[-/ .](\w{1,9})[-/ .](\d{4})", re.IGNORECASE)


class StatementError(ValueError):
    """The file is not a holdings statement we can read."""


@dataclass(frozen=True)
class ParsedHolding:
    name: str
    isin: str
    quantity: float
    avg_buy_price: float
    buy_value: float
    closing_price: float
    closing_value: float
    unrealised_pnl: float


@dataclass
class ParsedStatement:
    holdings: list[ParsedHolding]
    as_of_date: date | None = None
    warnings: list[str] = field(default_factory=list)


def _norm(text: object) -> str:
    return re.sub(r"\s+", " ", str(text or "").strip().lower())


def _to_float(value: object) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip().replace(",", "").replace("₹", "")
    if not text or text in {"-", "--", "N/A"}:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def _parse_as_on(cells: list[object]) -> date | None:
    for cell in cells:
        if not isinstance(cell, str):
            continue
        m = _AS_ON_RE.search(cell)
        if not m:
            continue
        day, month, year = m.groups()
        for fmt in ("%d %b %Y", "%d %B %Y", "%d %m %Y"):
            try:
                return datetime.strptime(f"{day} {month} {year}", fmt).date()
            except ValueError:
                continue
    return None


def _find_header(rows: list[list[object]]) -> tuple[int, dict[str, int]]:
    for idx, row in enumerate(rows[:_HEADER_SCAN_ROWS]):
        labels = [_norm(c) for c in row]
        if "isin" not in labels:
            continue
        mapping: dict[str, int] = {}
        for fld, aliases in _COLUMNS.items():
            for col, label in enumerate(labels):
                if label in aliases:
                    mapping.setdefault(fld, col)
                    break
        if all(f in mapping for f in _REQUIRED):
            return idx, mapping
    raise StatementError(
        "Could not find the holdings table. Expected a header row containing "
        "ISIN, Quantity, Average buy price and Closing price."
    )


def _close(a: float, b: float) -> bool:
    return abs(a - b) <= max(_TOLERANCE_ABS, _TOLERANCE_REL * max(abs(a), abs(b)))


def parse_groww_holdings(source: bytes | str | Path) -> ParsedStatement:
    """Parse a Groww holdings statement into holdings plus consistency warnings."""
    try:
        stream = io.BytesIO(source) if isinstance(source, bytes) else str(source)
        wb = load_workbook(stream, read_only=True, data_only=True)
    except Exception as exc:  # zip/xml errors from openpyxl are all "not a valid xlsx"
        raise StatementError(f"Not a readable .xlsx file: {exc}") from exc

    try:
        ws = wb.worksheets[0]
        rows = [list(r) for r in ws.iter_rows(values_only=True)]
    finally:
        wb.close()

    header_idx, col = _find_header(rows)
    result = ParsedStatement(
        holdings=[],
        as_of_date=_parse_as_on([c for r in rows[:header_idx] for c in r]),
    )

    def cell(row: list[object], fld: str) -> object:
        i = col.get(fld)
        return row[i] if i is not None and i < len(row) else None

    seen: set[str] = set()
    for offset, row in enumerate(rows[header_idx + 1 :], start=header_idx + 2):
        isin = str(cell(row, "isin") or "").strip().upper()
        if not isin:
            continue  # blank spacer or totals row
        if not _ISIN_RE.match(isin):
            result.warnings.append(f"Row {offset}: skipped, '{isin}' is not a valid ISIN.")
            continue
        if isin in seen:
            result.warnings.append(f"Row {offset}: skipped, duplicate ISIN {isin}.")
            continue

        nums = {
            f: _to_float(cell(row, f))
            for f in ("quantity", "avg_buy_price", "buy_value",
                      "closing_price", "closing_value", "unrealised_pnl")
        }
        missing = [f for f in _REQUIRED if f != "isin" and nums[f] is None]
        if missing:
            result.warnings.append(f"Row {offset} ({isin}): skipped, unreadable {', '.join(missing)}.")
            continue

        qty = nums["quantity"]
        avg = nums["avg_buy_price"]
        ltp = nums["closing_price"]
        # Optional totals: when absent, derive them. Derived (not reported) values
        # are the only place we compute; they are flagged so they are traceable.
        buy_value = nums["buy_value"]
        closing_value = nums["closing_value"]
        pnl = nums["unrealised_pnl"]
        if buy_value is None:
            buy_value = qty * avg
            result.warnings.append(f"Row {offset} ({isin}): buy value missing, derived from qty x avg.")
        if closing_value is None:
            closing_value = qty * ltp
            result.warnings.append(f"Row {offset} ({isin}): closing value missing, derived from qty x price.")
        if pnl is None:
            pnl = closing_value - buy_value
            result.warnings.append(f"Row {offset} ({isin}): P&L missing, derived from values.")

        name = str(cell(row, "name") or isin).strip()
        if qty <= 0:
            result.warnings.append(f"Row {offset} ({name}): skipped, quantity {qty:g} is not positive.")
            continue
        if not _close(qty * avg, buy_value):
            result.warnings.append(f"{name}: buy value {buy_value:,.2f} != qty x avg {qty * avg:,.2f}.")
        if not _close(qty * ltp, closing_value):
            result.warnings.append(f"{name}: closing value {closing_value:,.2f} != qty x price {qty * ltp:,.2f}.")
        if not _close(closing_value - buy_value, pnl):
            result.warnings.append(
                f"{name}: P&L {pnl:,.2f} != closing - buy {closing_value - buy_value:,.2f}."
            )

        seen.add(isin)
        result.holdings.append(
            ParsedHolding(
                name=name, isin=isin, quantity=qty, avg_buy_price=avg, buy_value=buy_value,
                closing_price=ltp, closing_value=closing_value, unrealised_pnl=pnl,
            )
        )

    if not result.holdings:
        raise StatementError("The holdings table was found but contained no valid rows.")
    return result
