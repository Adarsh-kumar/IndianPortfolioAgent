from __future__ import annotations

from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from indian_portfolio_agent.acquire.sources.rbi_sectoral_credit import (
    RBI_BULLETIN_URL,
    RBI_SECTORAL_INDEX_URL,
    parse_rbi_bulletin_credit_table,
    parse_rbi_sectoral_press_release,
)
from indian_portfolio_agent.db.models import Base, MacroIndicator
from indian_portfolio_agent.retrieve.india_quant_sync import (
    load_india_sector_quant,
    sync_rbi_sectoral_credit_to_db,
)
from indian_portfolio_agent.retrieve.macro_sync import audit_macro_freshness

_BULLETIN_INDEX = """
<html><body>
  <a href="BS_ViewBulletin.aspx?Id=24606">15. Deployment of Gross Bank Credit by Major Sectors</a>
  <a href="BS_ViewBulletin.aspx?Id=24607">16. Industry-wise Deployment of Gross Bank Credit</a>
</body></html>
"""

_TABLE_15_HTML = """
<html><body><table>
  <tr><td colspan="7">15. Deployment of Gross Bank Credit by Major Sectors</td></tr>
  <tr><td>Sector</td><td colspan="4">Outstanding as on</td><td colspan="2">Growth (%)</td></tr>
  <tr><td></td><td>Mar. 31, 2026</td><td>2025</td><td>2026</td><td>2026</td><td>Financial year so far</td><td>Y-o-Y</td></tr>
  <tr><td></td><td></td><td>Sep. 19</td><td>Aug. 31</td><td>Sep. 30</td><td>2026-27</td><td>2026</td></tr>
  <tr><td>1</td><td>2</td><td>3</td><td>4</td><td>5</td><td>6</td><td>7</td></tr>
  <tr><td>III. Non-food Credit</td><td>21291163</td><td>19218673</td><td>22275525</td><td>22898371</td><td>7.5</td><td>19.1</td></tr>
  <tr><td>1. Agriculture &amp; Allied Activities</td><td>2643583</td><td>2358825</td><td>2725109</td><td>2819238</td><td>6.6</td><td>19.5</td></tr>
  <tr><td>2. Industry (Micro and Small, Medium and Large)</td><td>4610545</td><td>4166495</td><td>4823242</td><td>4977182</td><td>8.0</td><td>19.5</td></tr>
  <tr><td>3. Services</td><td>5998172</td><td>5057536</td><td>6239757</td><td>6489608</td><td>8.2</td><td>28.3</td></tr>
  <tr><td>3.9 Non-Banking Financial Companies (NBFCs) 2 of which,</td><td>2069882</td><td>1589140</td><td>2163602</td><td>2252996</td><td>8.8</td><td>41.8</td></tr>
</table></body></html>
"""

_TABLE_16_HTML = """
<html><body><table>
  <tr><td colspan="7">16. Industry-wise Deployment of Gross Bank Credit</td></tr>
  <tr><td>Industry</td><td colspan="4">Outstanding as on</td><td colspan="2">Growth (%)</td></tr>
  <tr><td></td><td>Mar. 31, 2026</td><td>2025</td><td>2026</td><td>2026</td><td>Financial year so far</td><td>Y-o-Y</td></tr>
  <tr><td></td><td></td><td>Sep. 19</td><td>Aug. 31</td><td>Sep. 30</td><td>2026-27</td><td>2026</td></tr>
  <tr><td>2.9 Chemicals &amp; Chemical Products</td><td>308539</td><td>285125</td><td>339617</td><td>357947</td><td>16.0</td><td>25.5</td></tr>
  <tr><td>2.9.2 Drugs &amp; Pharmaceuticals</td><td>104630</td><td>91586</td><td>109564</td><td>111382</td><td>6.5</td><td>21.6</td></tr>
  <tr><td>2.14 All Engineering</td><td>318241</td><td>268452</td><td>345811</td><td>365142</td><td>14.7</td><td>36.0</td></tr>
</table></body></html>
"""

_PR_INDEX = '<html><body><a href="BS_PressReleaseDisplay.aspx?prid=64074">Sectoral Deployment - October 2026</a></body></html>'
_PR_HTML = """
<html><body><p>
On a year-on-year (y-o-y) basis, non-food bank credit 2 grew by 19.3 per cent as on the fortnight ended October 31, 2026.
Credit to agriculture and allied activities registered a y-o-y growth of 17.6 per cent.
Credit to industry recorded a y-o-y growth of 18.1 per cent.
Credit to services sector registered a y-o-y growth of 24.3 per cent.
</p></body></html>
"""


def test_parse_rbi_bulletin_tables_and_press_release():
    as_of, t15 = parse_rbi_bulletin_credit_table(_TABLE_15_HTML)
    assert as_of == "2026-09-30"
    assert t15["Non-food Credit"]["yoy_pct"] == 19.1
    assert t15["Non-Banking Financial Companies (NBFCs)"]["yoy_pct"] == 41.8
    assert "nbfc_credit" in t15["Non-Banking Financial Companies (NBFCs)"]["sub_sectors"]

    _, t16 = parse_rbi_bulletin_credit_table(_TABLE_16_HTML)
    assert t16["Chemicals & Chemical Products"]["yoy_pct"] == 25.5
    assert t16["All Engineering"]["yoy_pct"] == 36.0
    assert t16["Chemicals & Chemical Products"]["mom_pct"] == 5.4

    pr = parse_rbi_sectoral_press_release(_PR_HTML)
    assert pr["as_of"] == "2026-10-31"
    assert pr["non_food_yoy_pct"] == 19.3
    assert pr["pillars"]["Industry"] == 18.1


def test_sync_rbi_sectoral_credit_to_db_updates_macro_and_yaml(tmp_path):
    class _FakeClient:
        def get_text(self, url: str) -> str:
            if url == RBI_BULLETIN_URL:
                return _BULLETIN_INDEX
            if "Id=24606" in url:
                return _TABLE_15_HTML
            if "Id=24607" in url:
                return _TABLE_16_HTML
            if url == RBI_SECTORAL_INDEX_URL:
                return _PR_INDEX
            if "prid=64074" in url:
                return _PR_HTML
            raise AssertionError(f"unexpected url: {url}")

    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    Base.metadata.create_all(engine)
    maker = sessionmaker(engine, expire_on_commit=False)

    with maker() as s:
        res = sync_rbi_sectoral_credit_to_db(s, data_dir=tmp_path, client=_FakeClient())
        assert res.as_of_date == "2026-10-31"
        assert res.macro_upserted == 1
        row = s.scalar(select(MacroIndicator).where(MacroIndicator.series_id == "india_credit_growth_yoy_pct"))
        assert row is not None
        assert row.value == 19.3
        rep = audit_macro_freshness(s, as_of_date="2026-12-21")
        assert "india_credit_growth_yoy_pct" in rep.fresh_series

    yml = load_india_sector_quant(tmp_path / "india_sector_quant.yaml")
    assert yml["india_credit_growth_yoy_pct"] == 19.3
    assert yml["rbi_credit_sectors"]["All Engineering"]["yoy_pct"] == 36.0
    assert yml["rbi_credit_sectors"]["Industry (Micro and Small, Medium and Large)"]["yoy_pct"] == 18.1
