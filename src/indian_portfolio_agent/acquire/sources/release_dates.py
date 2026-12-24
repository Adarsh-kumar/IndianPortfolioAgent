"""
Curated release dates, keyed by the start year of the fiscal year the document covers.

These are the dates a document became public (Parliament presentation), i.e. the
earliest date a backtest may act on it. They were entered from memory of the public
record and are marked ``date_basis='curated'``: spot-check them against the
documents before relying on a result. Years not listed are left undated on purpose.
"""
from __future__ import annotations

# Economic Survey for FY (start year) -> date tabled in Parliament.
ECONOMIC_SURVEY: dict[int, str] = {
    2009: "2010-02-26", 2010: "2011-02-25", 2011: "2012-03-15", 2012: "2013-02-27",
    2013: "2014-07-09", 2014: "2015-02-27", 2015: "2016-02-26", 2016: "2017-01-31",
    2017: "2018-01-29", 2018: "2019-07-04", 2019: "2020-01-31", 2020: "2021-01-29",
    2021: "2022-01-31", 2022: "2023-01-31", 2023: "2024-07-22", 2024: "2025-01-31",
}

# Union Budget for FY (start year) -> presentation date. ``(year, True)`` = interim / vote-on-account.
UNION_BUDGET: dict[tuple[int, bool], str] = {
    (2010, False): "2010-02-26", (2011, False): "2011-02-28", (2012, False): "2012-03-16",
    (2013, False): "2013-02-28", (2014, True): "2014-02-17", (2014, False): "2014-07-10",
    (2015, False): "2015-02-28", (2016, False): "2016-02-29", (2017, False): "2017-02-01",
    (2018, False): "2018-02-01", (2019, True): "2019-02-01", (2019, False): "2019-07-05",
    (2020, False): "2020-02-01", (2021, False): "2021-02-01", (2022, False): "2022-02-01",
    (2023, False): "2023-02-01", (2024, True): "2024-02-01", (2024, False): "2024-07-23",
    (2025, False): "2025-02-01",
}
