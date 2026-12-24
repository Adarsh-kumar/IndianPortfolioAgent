from __future__ import annotations

import json

from indian_portfolio_agent.acquire.sources.global_macro_releases import (
    CHINA_GOV_STATS_URL,
    NEWSONAIR_PMI_JSON_URL,
    NYFED_EFFR_URL,
    PRNEWSWIRE_ISM_URL,
    fetch_global_macro_releases,
    parse_china_gov_ppi_index,
    parse_newsonair_india_pmi_json,
    parse_nyfed_effr_json,
    parse_prnewswire_ism_pmi,
)

_CHINA_HTML = """
<html><body>
  <a href="//english.www.gov.cn/archive/statistics/202612/09/content_WS6b19493ac6d00ca5f9a0ed22.html">
    China's PPI rises 5.3 pct in November
  </a>
  <a href="//english.www.gov.cn/archive/statistics/202611/09/content_WS6b000001.html">
    China's PPI falls 2.1 pct in October
  </a>
</body></html>
"""

_CHINA_JAN_ROLLOVER_HTML = """
<html><body>
  <a href="//english.www.gov.cn/archive/statistics/202701/09/content_WS99.html">
    China's PPI remains flat in December
  </a>
</body></html>
"""

_NEWSONAIR_JSON = json.dumps([
    {
        "date": "2026-09-03T17:27:26",
        "title": {"rendered": "PMI Business Activity Index rises to 54.1 in August"},
        "content": {"rendered": "<p>HSBC India Services PMI rose to 54.1 in August.</p>"},
    },
    {
        "date": "2026-12-01T16:11:02",
        "title": {"rendered": "India’s manufacturing activity reaches nine-month high in November"},
        "content": {
            "rendered": "<p>The seasonally adjusted HSBC India Manufacturing Purchasing Managers’ Index (PMI) rose to 55.7 in November, up from 54.7 in October.</p>"
        },
    },
])

_PRN_ISM_HTML = """
<html><body>
  <a href="/news-releases/services-pmi-at-55-8.html">
    Dec 03, 2026, 10:00 ET Services PMI® at 55.8%; November 2026 ISM® Services PMI® Report
  </a>
  <a href="/news-releases/manufacturing-pmi-at-55-4.html">
    Dec 01, 2026, 10:00 ET Manufacturing PMI® at 55.4%; November 2026 ISM® Manufacturing PMI® Report
  </a>
  <a href="/news-releases/manufacturing-pmi-at-54.html">
    Jun 01, 2026, 10:00 ET Manufacturing PMI® at 54%; May 2026 ISM® Manufacturing PMI® Report
  </a>
</body></html>
"""

_PRN_MOJIBAKE_HTML = """
<html><body>
  <a href="/news-releases/manufacturing-pmi-at-55-4.html">
    Dec 01, 2026, 10:00 ET Manufacturing PMIÂ® at 55.4%; November 2026 ISMÂ® Manufacturing PMI® Report
  </a>
</body></html>
"""

_NYFED_JSON = json.dumps({
    "refRates": [
        {"effectiveDate": "2026-12-17", "type": "EFFR", "percentRate": 4.14},
        {"effectiveDate": "2026-12-18", "type": "EFFR", "percentRate": 4.14},
    ]
})


class _StubClient:
    def __init__(self, payloads: dict[str, str]):
        self.payloads = payloads

    def get_text(self, url: str) -> str:
        return self.payloads[url]


def test_parse_china_gov_ppi_index_and_year_rollover():
    nov = parse_china_gov_ppi_index(_CHINA_HTML)
    assert nov is not None
    assert nov["value"] == 5.3
    assert nov["obs_date"] == "2026-11-30"
    assert nov["published_at"] == "2026-12-09"

    dec = parse_china_gov_ppi_index(_CHINA_JAN_ROLLOVER_HTML)
    assert dec is not None
    assert dec["value"] == 0.0
    assert dec["obs_date"] == "2026-12-31"


def test_parse_india_pmi_ism_pmi_and_nyfed():
    in_pmi = parse_newsonair_india_pmi_json(_NEWSONAIR_JSON)
    assert in_pmi is not None
    assert in_pmi["series_id"] == "india_mfg_pmi"
    assert in_pmi["value"] == 55.7
    assert in_pmi["obs_date"] == "2026-11-30"

    us_pmi = parse_prnewswire_ism_pmi(_PRN_ISM_HTML)
    assert us_pmi is not None
    assert us_pmi["series_id"] == "us_ism_mfg_pmi"
    assert us_pmi["value"] == 55.4
    assert us_pmi["obs_date"] == "2026-11-30"

    us_pmi_mojibake = parse_prnewswire_ism_pmi(_PRN_MOJIBAKE_HTML)
    assert us_pmi_mojibake is not None
    assert us_pmi_mojibake["value"] == 55.4
    assert us_pmi["published_at"] == "2026-12-01"

    effr = parse_nyfed_effr_json(_NYFED_JSON)
    assert effr is not None
    assert effr["obs_date"] == "2026-12-18"
    assert effr["value"] == 4.14


def test_fetch_global_macro_releases_combines_all_four():
    client = _StubClient({
        CHINA_GOV_STATS_URL: _CHINA_HTML,
        NEWSONAIR_PMI_JSON_URL: _NEWSONAIR_JSON,
        PRNEWSWIRE_ISM_URL: _PRN_ISM_HTML,
        NYFED_EFFR_URL: _NYFED_JSON,
    })
    rows = fetch_global_macro_releases(client=client, as_of_date="2026-12-21")
    by_id = {r["series_id"]: r for r in rows}
    assert set(by_id) == {"china_ppi_yoy_pct", "india_mfg_pmi", "us_ism_mfg_pmi", "fed_funds_rate_pct"}
    assert by_id["china_ppi_yoy_pct"]["value"] == 5.3
    assert by_id["india_mfg_pmi"]["value"] == 55.7
    assert by_id["us_ism_mfg_pmi"]["value"] == 55.4
    assert by_id["fed_funds_rate_pct"]["value"] == 4.14
