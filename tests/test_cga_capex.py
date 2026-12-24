from __future__ import annotations

from indian_portfolio_agent.acquire.sources.cga_capex import (
    extract_cga_iframe_src,
    fetch_cga_union_capex,
    parse_cga_data_summary,
    parse_cga_ministry_expenditure,
)

_WRAPPER_HTML = """
<html><body>
  <iframe src="/writereaddata/MonthAccount/102026/DATA2627.htm?rand=1153295977"></iframe>
</body></html>
"""

_PREV_WRAPPER_HTML = """
<html><body>
  <iframe src="/writereaddata/MonthAccount/102025/DATA2526.htm?rand=1303253024"></iframe>
</body></html>
"""

_CUR_DATA_HTML = """
<html><body><table>
  <tr><td>1</td><td>Revenue Receipts</td><td></td><td>3533150</td><td>1867848</td><td>52.9%</td><td>(51.6%)</td></tr>
  <tr><td>10</td><td>Capital Expenditure</td><td></td><td>1221821</td><td>704930</td><td>57.7%</td><td>(55.1%)</td></tr>
  <tr><td>12</td><td>Total Expenditure(8+10)</td><td><a href="TotalExpenditure2610.HTM">(Details)</a></td><td>5347315</td><td>2905415</td><td>54.3%</td><td>(51.8%)</td></tr>
  <tr><td>13</td><td>Fiscal Deficit(12-7)</td><td></td><td>1695768</td><td>954370</td><td>56.3%</td><td>(52.6%)</td></tr>
</table></body></html>
"""

_PREV_DATA_HTML = """
<html><body><table>
  <tr><td>10</td><td>Capital Expenditure</td><td></td><td>1121090</td><td>617743</td><td>55.1%</td><td>(42.0%)</td></tr>
</table></body></html>
"""

_MINISTRY_HTML = """
<html><body><table>
  <tr><td></td><td>MINISTRY OF RAILWAYS</td><td>281377.32</td><td>238622.85</td><td>85%</td><td>77%</td></tr>
  <tr><td>21</td><td>Capital Outlay onDefenceServices</td><td>219306.47</td><td>105855.85</td><td>48%</td><td>57%</td></tr>
  <tr><td></td><td>MINISTRY OF NEW AND RENEWABLE ENERGY</td><td>32914.67</td><td>23899.46</td><td>73%</td><td>39%</td></tr>
  <tr><td></td><td>MINISTRY OF HEAVY INDUSTRIES</td><td>7939.90</td><td>4923.51</td><td>62%</td><td>15%</td></tr>
</table></body></html>
"""


class _StubClient:
    def __init__(self, pages: dict[str, str]):
        self.pages = pages

    def get_text(self, url: str) -> str:
        if url not in self.pages:
            raise RuntimeError(f"missing stub {url}")
        return self.pages[url]


def test_parse_cga_iframe_summary_and_ministries():
    iframe_url = extract_cga_iframe_src(_WRAPPER_HTML)
    assert iframe_url == "https://cga.nic.in/writereaddata/MonthAccount/102026/DATA2627.htm"

    summary = parse_cga_data_summary(_CUR_DATA_HTML, base_data_url=iframe_url)
    assert summary["capital_expenditure"]["be_inr_cr"] == 1221821.0
    assert summary["capital_expenditure"]["actuals_inr_cr"] == 704930.0
    assert summary["capital_expenditure"]["pct_of_be"] == 57.7
    assert summary["capital_expenditure"]["coppy_pct_of_be"] == 55.1
    assert summary["_total_expenditure_url"]["href"] == (
        "https://cga.nic.in/writereaddata/MonthAccount/102026/TotalExpenditure2610.HTM"
    )

    mins = parse_cga_ministry_expenditure(_MINISTRY_HTML)
    assert mins["Ministry of Railways"]["pace_delta_pp"] == 8.0
    assert mins["Defence Capital Outlay"]["pct_of_be"] == 48.0
    assert mins["Defence Capital Outlay"]["pace_delta_pp"] == -9.0
    assert mins["Ministry of New & Renewable Energy"]["pace_delta_pp"] == 34.0
    assert mins["Ministry of Heavy Industries"]["canonical_sectors"] == ["Manufacturing", "Automotive"]


def test_fetch_cga_union_capex_yoy_computation():
    client = _StubClient({
        "https://cga.nic.in/MonthlyReport/Published/10/2026-2027.aspx": _WRAPPER_HTML,
        "https://cga.nic.in/writereaddata/MonthAccount/102026/DATA2627.htm": _CUR_DATA_HTML,
        "https://cga.nic.in/MonthlyReport/Published/10/2025-2026.aspx": _PREV_WRAPPER_HTML,
        "https://cga.nic.in/writereaddata/MonthAccount/102025/DATA2526.htm": _PREV_DATA_HTML,
        "https://cga.nic.in/writereaddata/MonthAccount/102026/TotalExpenditure2610.HTM": _MINISTRY_HTML,
    })
    res = fetch_cga_union_capex(client=client, as_of_date="2026-12-21")
    assert res["cga_as_of"] == "2026-10-31"
    # (704930 / 617743 - 1) * 100 = 14.1138 -> 14.11
    assert res["union_capex_ytd_yoy_pct"] == 14.11
    assert res["macro_rows"][0]["series_id"] == "union_capex_ytd_yoy_pct"
    assert res["macro_rows"][0]["value"] == 14.11
    assert "Ministry of Railways" in res["cga_capex_sectors"]
