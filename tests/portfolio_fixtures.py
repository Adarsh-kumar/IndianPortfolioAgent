"""Builders for Groww-style holdings statements (synthetic numbers, real public ISINs)."""
from __future__ import annotations

import io

from openpyxl import Workbook

HEADER = ["Stock Name", "ISIN", "Quantity", "Average buy price", "Buy value",
          "Closing price", "Closing value", "Unrealised P&L"]

# name, isin, qty, avg, ltp  -> totals derived so the statement is self-consistent
ROWS = [
    ("BHARAT ELECTRONICS LTD", "INE263A01024", 100, 400.0, 380.0),   # loser
    ("BSE LIMITED", "INE118H01025", 10, 1000.0, 1500.0),             # winner
    ("CONCORD BIOTECH LIMITED", "INE338H01029", 50, 700.0, 500.0),   # loser
]


def make_statement(rows=ROWS, *, preamble=True, totals_row=True, header=HEADER, extra=()) -> bytes:
    wb = Workbook()
    ws = wb.active
    if preamble:
        ws.append(["Holdings Statement for Stocks"])
        ws.append(["Name", "TEST USER"])
        ws.append(["Unique Client Code", "0000000000"])
        ws.append(["Holdings balance as on 28 November 2025"])
        ws.append([])
    ws.append(header)
    for name, isin, qty, avg, ltp in rows:
        ws.append([name, isin, qty, avg, qty * avg, ltp, qty * ltp, qty * ltp - qty * avg])
    for r in extra:
        ws.append(list(r))
    if totals_row:
        ws.append([])
        ws.append(["Total", None, None, None, 1, None, 1, 0])
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()
