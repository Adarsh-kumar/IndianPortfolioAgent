from datetime import date

import pytest
from portfolio_fixtures import HEADER, ROWS, make_statement

from indian_portfolio_agent.portfolio.parser import StatementError, parse_groww_holdings


def test_parses_holdings_exactly_as_reported():
    parsed = parse_groww_holdings(make_statement())
    assert [h.isin for h in parsed.holdings] == [r[1] for r in ROWS]
    bel = parsed.holdings[0]
    assert (bel.name, bel.quantity, bel.avg_buy_price, bel.closing_price) == (
        "BHARAT ELECTRONICS LTD", 100, 400.0, 380.0)
    assert bel.buy_value == 40000.0 and bel.closing_value == 38000.0 and bel.unrealised_pnl == -2000.0
    assert parsed.warnings == []


def test_finds_header_below_preamble_and_reads_as_on_date():
    parsed = parse_groww_holdings(make_statement(preamble=True))
    assert parsed.as_of_date == date(2025, 11, 28)
    assert len(parsed.holdings) == 3


def test_works_with_no_preamble():
    parsed = parse_groww_holdings(make_statement(preamble=False))
    assert len(parsed.holdings) == 3 and parsed.as_of_date is None


def test_totals_row_is_not_a_holding():
    parsed = parse_groww_holdings(make_statement(totals_row=True))
    assert all(h.name != "Total" for h in parsed.holdings)


def test_client_identity_never_reaches_the_result():
    parsed = parse_groww_holdings(make_statement())
    blob = repr(parsed)
    assert "TEST USER" not in blob and "0000000000" not in blob


def test_header_spellings_and_string_numbers():
    header = ["Company Name", "ISIN", "Qty", "Avg Price", "Invested Value",
              "LTP", "Current Value", "Unrealized P&L"]
    extra = [("ADANI POWER LTD", "INE814H01029", "1,000", "10.50", "10,500.00", "11.00", "11,000.00", "500.00")]
    parsed = parse_groww_holdings(make_statement(rows=[], header=header, extra=extra))
    h = parsed.holdings[0]
    assert (h.quantity, h.buy_value, h.closing_value) == (1000.0, 10500.0, 11000.0)


def test_inconsistent_row_is_warned_not_silently_accepted():
    extra = [("BAD CO LTD", "INE000A01010", 10, 100.0, 5000.0, 110.0, 1100.0, 100.0)]  # buy value wrong
    parsed = parse_groww_holdings(make_statement(extra=extra))
    assert any("BAD CO LTD" in w and "buy value" in w for w in parsed.warnings)
    assert len(parsed.holdings) == 4  # still imported, but flagged


def test_invalid_and_duplicate_isin_rows_are_skipped_with_warning():
    extra = [("NOT AN ISIN", "12345", 1, 1.0, 1.0, 1.0, 1.0, 0.0),
             ("DUP", ROWS[0][1], 1, 1.0, 1.0, 1.0, 1.0, 0.0)]
    parsed = parse_groww_holdings(make_statement(extra=extra))
    assert len(parsed.holdings) == 3
    assert any("not a valid ISIN" in w for w in parsed.warnings)
    assert any("duplicate" in w for w in parsed.warnings)


def test_missing_optional_totals_are_derived_and_flagged():
    header = ["Stock Name", "ISIN", "Quantity", "Average buy price", "Closing price"]
    extra = [("X LTD", "INE263A01024", 10, 100.0, 120.0)]
    parsed = parse_groww_holdings(make_statement(rows=[], header=header, extra=extra, totals_row=False))
    h = parsed.holdings[0]
    assert (h.buy_value, h.closing_value, h.unrealised_pnl) == (1000.0, 1200.0, 200.0)
    assert any("derived" in w for w in parsed.warnings)


def test_rejects_non_xlsx_bytes():
    with pytest.raises(StatementError, match="readable .xlsx"):
        parse_groww_holdings(b"not a spreadsheet")


def test_rejects_sheet_without_holdings_table():
    from io import BytesIO
    from openpyxl import Workbook
    wb = Workbook(); wb.active.append(["hello", "world"]); buf = BytesIO(); wb.save(buf)
    with pytest.raises(StatementError, match="holdings table"):
        parse_groww_holdings(buf.getvalue())


def test_table_with_no_valid_rows_is_an_error():
    with pytest.raises(StatementError, match="no valid rows"):
        parse_groww_holdings(make_statement(rows=[], totals_row=False))
