from __future__ import annotations

from pathlib import Path

from indian_portfolio_agent.acquire.sources.dgtr_remedies import (
    DGTR_AD_URL,
    DGTR_HOME_URL,
    classify_dgtr_sector,
    dgtr_cases_to_policy_claims,
    fetch_dgtr_trade_remedies,
    parse_dgtr_case_detail,
    parse_dgtr_case_links,
)
from indian_portfolio_agent.retrieve.policy_compiler import merge_and_save_policy_claims

_LIST_HTML = """
<html><body>
  <a href="/en/anti-dumping-guidelines/proforma-ssr">Proforma for SSR</a>
  <a href="/en/anti-dumping-cases/initiation-anti-dumping-investigation-concerning-imports-clavulanic-acid-also">
    Initiation of Anti-Dumping Investigation concerning imports of Clavulanic Acid (also known as Potassium Clavulanate)
  </a>
  <a href="/en/anti-dumping-cases/anti-dumping-investigation-concerning-imports-cold-rolled-flat-products">
    Anti-Dumping Investigation concerning imports of Cold rolled Flat Products of Stainless Steel originating in China PR
  </a>
  <a href="/en/anti-dumping-cases/sunset-review-sodium-hydrosulphite">
    Sunset Review Investigation concerning imports of Sodium Hydrosulphite originating in or exported from China PR
  </a>
</body></html>
"""

_DETAIL_CLAV = """
<html><body>
  <h1>Initiation of Anti-Dumping Investigation concerning imports of Clavulanic Acid...</h1>
  <div>Home/ Initiation of Anti-Dumping Investigation concerning imports of Clavulanic Acid (also known as Potassium Clavulanate) and its Amine Salt originating in or exported from China PR and the European Union Left Menu</div>
  <a href="https://dgtr.gov.in/sites/default/files/2026-12/Notification_PUC_PCN.pdf">PDF</a>
</body></html>
"""

_DETAIL_SSR = """
<html><body>
  <h1>Sunset Review Investigation concerning imports of Sodium Hydrosulphite originating in or exported from China PR</h1>
  <a href="https://dgtr.gov.in/sites/default/files/2026-11/SSR_Final.pdf">PDF</a>
</body></html>
"""


class _StubClient:
    def __init__(self, pages: dict[str, str]):
        self.pages = pages

    def get_text(self, url: str) -> str:
        return self.pages.get(url, "")


def test_classify_dgtr_sectors_accurately():
    assert classify_dgtr_sector("Clavulanic Acid imports")[0] == "Pharmaceuticals"
    assert classify_dgtr_sector("Sodium Hydrosulphite chemical imports")[0] == "Manufacturing"
    assert classify_dgtr_sector("Cold rolled Flat Products of Stainless Steel")[0] == "Steel & Metals"
    assert classify_dgtr_sector("Nylon 6 Chips and Granules")[0] == "Textiles & Apparel"


def test_parse_links_details_and_compile_policy_claims(tmp_path: Path):
    links = parse_dgtr_case_links(_LIST_HTML)
    assert len(links) == 3  # proforma excluded

    client = _StubClient({
        DGTR_AD_URL: _LIST_HTML,
        DGTR_HOME_URL: "",
        "https://www.dgtr.gov.in/en/anti-dumping-cases/initiation-anti-dumping-investigation-concerning-imports-clavulanic-acid-also": _DETAIL_CLAV,
        "https://www.dgtr.gov.in/en/anti-dumping-cases/sunset-review-sodium-hydrosulphite": _DETAIL_SSR,
    })
    res = fetch_dgtr_trade_remedies(client=client, max_cases=5, as_of_date="2026-12-21")
    assert res["dgtr_cases_count"] == 3
    assert res["dgtr_china_cases_count"] == 3
    assert len(res["claims"]) == 3

    by_sec = {c.sector: c for c in res["claims"]}
    assert by_sec["Pharmaceuticals"].published_date == "2026-12-01"
    assert by_sec["Pharmaceuticals"].commitment_stage == 1
    assert by_sec["Manufacturing"].commitment_stage == 2  # Sunset review
    assert "china_supply" in by_sec["Manufacturing"].affected_clusters

    claims_yaml = tmp_path / "policy_claims.yaml"
    summary1 = merge_and_save_policy_claims(res["claims"], claims_yaml)
    summary2 = merge_and_save_policy_claims(res["claims"], claims_yaml)
    assert summary1.added_count == 3
    assert summary2.added_count == 0
    assert summary2.updated_count == 0
