from __future__ import annotations

from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from indian_portfolio_agent.acquire.sources.nsdl_fpi import (
    NSDL_SELECTION_URL,
    parse_nsdl_fortnightly_selection,
    parse_nsdl_sector_report,
)
from indian_portfolio_agent.db.models import Base, MacroIndicator
from indian_portfolio_agent.retrieve.india_quant_sync import (
    load_india_sector_quant,
    sync_nsdl_fpi_to_db,
)
from indian_portfolio_agent.retrieve.macro_sync import audit_macro_freshness


def _build_nsdl_report_html(
    *,
    auc1_lbl: str,
    net1_lbl: str,
    net2_lbl: str,
    auc2_lbl: str,
    chem_flows: tuple[str, str],
    fin_flows: tuple[str, str],
    grand_flows: tuple[str, str],
) -> str:
    # Minimal faithful 4-block structure: 4 columns per block (INR Equity, INR Debt, USD Equity, USD Debt)
    return f"""
    <html><body><table>
      <tr>
        <td></td><td></td>
        <td colspan="4">{auc1_lbl}</td>
        <td colspan="4">{net1_lbl}</td>
        <td colspan="4">{net2_lbl}</td>
        <td colspan="4">{auc2_lbl}</td>
      </tr>
      <tr>
        <td></td><td></td>
        <td colspan="2">IN INR Cr.</td><td colspan="2">IN USD Mn</td>
        <td colspan="2">IN INR Cr.</td><td colspan="2">IN USD Mn</td>
        <td colspan="2">IN INR Cr.</td><td colspan="2">IN USD Mn</td>
        <td colspan="2">IN INR Cr.</td><td colspan="2">IN USD Mn</td>
      </tr>
      <tr>
        <td></td><td></td>
        <td>Equity</td><td>Debt</td><td>Equity</td><td>Debt</td>
        <td>Equity</td><td>Debt</td><td>Equity</td><td>Debt</td>
        <td>Equity</td><td>Debt</td><td>Equity</td><td>Debt</td>
        <td>Equity</td><td>Debt</td><td>Equity</td><td>Debt</td>
      </tr>
      <tr>
        <th>Sr. No.</th><th>Sectors</th>
        <th>Equity</th><th>Debt</th><th>Equity</th><th>Debt</th>
        <th>Equity</th><th>Debt</th><th>Equity</th><th>Debt</th>
        <th>Equity</th><th>Debt</th><th>Equity</th><th>Debt</th>
        <th>Equity</th><th>Debt</th><th>Equity</th><th>Debt</th>
      </tr>
      <tr>
        <td>1</td><td>Chemicals</td>
        <td>1,20,000</td><td>0</td><td>1300</td><td>0</td>
        <td>{chem_flows[0]}</td><td>0</td><td>0</td><td>0</td>
        <td>{chem_flows[1]}</td><td>0</td><td>0</td><td>0</td>
        <td>1,21,640</td><td>0</td><td>1310</td><td>0</td>
      </tr>
      <tr>
        <td>2</td><td>Financial Services</td>
        <td>23,50,000</td><td>0</td><td>25000</td><td>0</td>
        <td>{fin_flows[0]}</td><td>0</td><td>0</td><td>0</td>
        <td>{fin_flows[1]}</td><td>0</td><td>0</td><td>0</td>
        <td>24,02,492</td><td>0</td><td>26000</td><td>0</td>
      </tr>
      <tr>
        <td></td><td>Grand Total</td>
        <td>73,00,000</td><td>0</td><td>79000</td><td>0</td>
        <td>{grand_flows[0]}</td><td>0</td><td>0</td><td>0</td>
        <td>{grand_flows[1]}</td><td>0</td><td>0</td><td>0</td>
        <td>74,03,362</td><td>0</td><td>80000</td><td>0</td>
      </tr>
    </table></body></html>
    """


_SELECTION_HTML = """
<html><body><form><select name="ddlfortnighly">
  <option value="~/StaticReports/Fortnightly_Sector_wise_FII_Investment_Data/FIIInvestSector_Dec152026.html">DEC 15, 2026</option>
  <option value="~/StaticReports/Fortnightly_Sector_wise_FII_Investment_Data/FIIInvestSector_Nov302026.html">NOV 30, 2026</option>
  <option value="~/StaticReports/Fortnightly_Sector_wise_FII_Investment_Data/FIIInvestSector_Nov152026.html">NOV 15, 2026</option>
</select></form></body></html>
"""


def test_parse_nsdl_selection_and_dynamic_colspan_report():
    opts = parse_nsdl_fortnightly_selection(_SELECTION_HTML)
    assert len(opts) == 3
    assert opts[0] == (
        "2026-12-15",
        "https://www.fpi.nsdl.co.in/web/StaticReports/Fortnightly_Sector_wise_FII_Investment_Data/FIIInvestSector_Dec152026.html",
    )

    rep_html = _build_nsdl_report_html(
        auc1_lbl="AUC as on November 30, 2026",
        net1_lbl="Net Investment November 16-30, 2026",
        net2_lbl="Net Investment December 01-15, 2026",
        auc2_lbl="AUC as on December 15, 2026",
        chem_flows=("(1,500)", "-500"),
        fin_flows=("10,000", "15,000"),
        grand_flows=("8,500", "14,500"),
    )
    rep = parse_nsdl_sector_report(rep_html)
    assert rep is not None
    assert rep.report_date == "2026-12-15"
    assert rep.grand_total_closing_auc_inr_cr == 7403362.0
    assert len(rep.slices) == 2
    assert rep.slices[0].end_date == "2026-11-30"
    assert rep.slices[0].sector_flows_inr_cr["Chemicals"] == -1500.0
    assert rep.slices[1].end_date == "2026-12-15"
    assert rep.slices[1].sector_flows_inr_cr["Financial Services"] == 15000.0


def test_sync_nsdl_fpi_to_db_deduplicates_overlapping_fortnights(tmp_path):
    dec15 = _build_nsdl_report_html(
        auc1_lbl="AUC as on November 30, 2026",
        net1_lbl="Net Investment November 16-30, 2026",
        net2_lbl="Net Investment December 01-15, 2026",
        auc2_lbl="AUC as on December 15, 2026",
        chem_flows=("-1,000", "-2,000"),
        fin_flows=("5,000", "6,000"),
        grand_flows=("4,000", "4,000"),
    )
    # Deliberately overlaps Nov 16-30 to verify deduplication skips double-counting!
    nov30 = _build_nsdl_report_html(
        auc1_lbl="AUC as on November 15, 2026",
        net1_lbl="Net Investment November 01-15, 2026",
        net2_lbl="Net Investment November 16-30, 2026",
        auc2_lbl="AUC as on November 30, 2026",
        chem_flows=("-500", "-1,000"),
        fin_flows=("2,000", "5,000"),
        grand_flows=("1,500", "4,000"),
    )
    nov15 = _build_nsdl_report_html(
        auc1_lbl="AUC as on October 31, 2026",
        net1_lbl="Net Investment October 16-31, 2026",
        net2_lbl="Net Investment November 01-15, 2026",
        auc2_lbl="AUC as on November 15, 2026",
        chem_flows=("500", "-500"),
        fin_flows=("1,000", "2,000"),
        grand_flows=("1,500", "1,500"),
    )

    class _FakeClient:
        def get_text(self, url: str) -> str:
            if url == NSDL_SELECTION_URL:
                return _SELECTION_HTML
            if "Dec152026" in url:
                return dec15
            if "Nov302026" in url:
                return nov30
            if "Nov152026" in url:
                return nov15
            raise AssertionError(f"unexpected url: {url}")

    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    Base.metadata.create_all(engine)
    maker = sessionmaker(engine, expire_on_commit=False)

    with maker() as s:
        res = sync_nsdl_fpi_to_db(s, data_dir=tmp_path, client=_FakeClient(), num_fortnights=4)
        assert res.as_of_date == "2026-12-15"
        assert res.macro_upserted == 1
        assert res.sector_buckets_updated == 2

        row = s.scalar(select(MacroIndicator).where(MacroIndicator.series_id == "net_fpi_equity_90d_inr_cr"))
        assert row is not None
        # 4 unique fortnights: Oct16-31 (1500) + Nov1-15 (1500) + Nov16-30 (4000) + Dec1-15 (4000) = 11000
        assert row.value == 11000.0

        rep = audit_macro_freshness(s, as_of_date="2026-12-21")
        assert "net_fpi_equity_90d_inr_cr" in rep.fresh_series

    yml = load_india_sector_quant(tmp_path / "india_sector_quant.yaml")
    assert yml["net_fpi_equity_15d_inr_cr"] == 4000.0
    assert yml["net_fpi_equity_30d_inr_cr"] == 8000.0
    assert yml["net_fpi_equity_90d_inr_cr"] == 11000.0
    assert yml["fpi_sectors"]["Chemicals"]["net_90d_inr_cr"] == -3000.0
    assert "specialty_chemicals" in yml["fpi_sectors"]["Chemicals"]["sub_sectors"]
