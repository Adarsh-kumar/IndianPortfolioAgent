from __future__ import annotations

import json
from pathlib import Path

from indian_portfolio_agent.acquire.sources.policy_releases import (
    PolicyReleaseDoc,
    _parse_rss_items,
    is_equity_relevant_pib,
    parse_pib_release_html,
    parse_rbi_release_html,
    parse_sebi_circular_html,
)
from indian_portfolio_agent.analysis.policy_claims import PolicyClaim, load_policy_claims
from indian_portfolio_agent.api.schemas import DiagnoseHoldingIn, DiagnoseRequest
from indian_portfolio_agent.cli.sync_policy_claims import run_sync_policy_claims
from indian_portfolio_agent.portfolio.diagnostic_service import diagnose_portfolio
from indian_portfolio_agent.portfolio.snapshot_store import build_bundle_from_local_state
from indian_portfolio_agent.retrieve.policy_compiler import (
    compile_release_to_claims,
    merge_and_save_policy_claims,
)


def test_parse_rss_items_and_equity_relevance_filter():
    rss_xml = """ï»¿<?xml version="1.0" encoding="utf-8"?>
    <rss version="2.0">
      <channel>
        <item>
          <title>DAC approves capital acquisition proposals worth Rs 79,000 crore for Defence forces</title>
          <link>https://pib.gov.in/PressReleasePage.aspx?PRID=2100455</link>
          <pubDate>Tue, 01 Dec 2026 14:30:00 +0530</pubDate>
          <category>Ministry of Defence</category>
          <description>&lt;p&gt;Acceptance of Necessity accorded.&lt;/p&gt;</description>
        </item>
        <item>
          <title>Celebration of Annual Cultural Heritage Week</title>
          <link>https://pib.gov.in/PressReleasePage.aspx?PRID=2100499</link>
          <pubDate>Tue, 01 Dec 2026 12:00:00 +0530</pubDate>
          <category>Ministry of Culture</category>
          <description>Routine cultural programme.</description>
        </item>
      </channel>
    </rss>"""

    items = _parse_rss_items(rss_xml)
    assert len(items) == 2
    assert items[0]["published_date"] == "2026-12-01"
    assert is_equity_relevant_pib(items[0]) is True
    assert is_equity_relevant_pib(items[1]) is False


def test_html_parsers_for_pib_rbi_sebi():
    pib_html = """
    <html><body>
      <div class="MinistryNameSubhead">Ministry of Defence</div>
      <h2 id="Titleh1">DAC clears indigenous radar &amp; naval systems worth Rs 45,000 crore</h2>
      <div class="ReleaseDateSubHeaddateTime">Posted On: 01 DEC 2026 5:00PM by PIB Delhi</div>
      <div id="ltrBody">
        <p>The Defence Acquisition Council has accorded Acceptance of Necessity for domestic radars
        and naval electronics procurement exceeding Rs 45,000 crore from Indian shipyards and DPSUs.</p>
      </div>
    </body></html>"""
    pib_doc = parse_pib_release_html(
        pib_html, "https://pib.gov.in/PressReleasePage.aspx?PRID=2100455"
    )
    assert pib_doc is not None
    assert pib_doc.doc_id == "pib:2100455"
    assert pib_doc.published_date == "2026-12-01"
    assert "Ministry of Defence" in pib_doc.ministry_or_dept
    assert "Acceptance of Necessity" in pib_doc.text

    rbi_html = """
    <html><body>
      <table class="tablebg">
        <tr><td class="tableheader"><b>Date : Dec 05, 2026</b></td></tr>
        <tr><td class="tableheader">RBI cuts repo rate by 25 bps to 6.00%</td></tr>
        <tr><td class="tablecontent2">The Monetary Policy Committee decided to reduce the policy repo rate
        by 25 basis points to 6.00 percent with immediate effect to support durable growth.</td></tr>
      </table>
    </body></html>"""
    rbi_doc = parse_rbi_release_html(rbi_html, 19888)
    assert rbi_doc is not None
    assert rbi_doc.doc_id == "rbi:19888"
    assert rbi_doc.published_date == "2026-12-05"
    assert "25 basis points" in rbi_doc.text

    sebi_html = """
    <html><body>
      <h1>Measures to Strengthen Equity Index Derivatives Framework</h1>
      <div class="cover_area">
        <span>Dec 10, 2026</span>
        <p>SEBI mandates rationalisation of weekly expiry contracts and higher lot sizes effective next quarter.</p>
      </div>
    </body></html>"""
    sebi_doc = parse_sebi_circular_html(
        sebi_html,
        "https://www.sebi.gov.in/legal/circulars/dec-2026/derivatives-framework_91234.html",
    )
    assert sebi_doc is not None
    assert sebi_doc.doc_id == "sebi:derivatives-framework_91234"
    assert sebi_doc.published_date == "2026-12-10"
    assert "weekly expiry contracts" in sebi_doc.text


def test_compile_release_verifies_quotes_splits_value_chain_and_rejects_hallucinations():
    doc = PolicyReleaseDoc(
        doc_id="pib:dgtr-phenol-2026",
        source_type="pib",
        title="DGTR imposes anti-dumping duty on imported phenol from China",
        url="https://pib.gov.in/PressReleasePage.aspx?PRID=2100888",
        published_date="2026-11-18",
        ministry_or_dept="Ministry of Commerce and Industry",
        text=(
            "The Directorate General of Trade Remedies imposed definitive anti-dumping duty of "
            "USD 185 per MT on phenol imports from China for five years. "
            "Domestic phenol manufacturers gain pricing protection against predatory Chinese dumping, "
            "while downstream resin and pharma intermediate producers face higher feedstock costs."
        ),
    )

    def fake_chat(_messages, _model):
        return json.dumps({
            "claims": [
                {
                    "claim_id": "dgtr-phenol-up",
                    "sector": "Manufacturing",
                    "sub_theme": "phenol_anti_dumping",
                    "value_chain_role": "upstream_producer",
                    "mechanism": "import_tariff_qco",
                    "commitment_stage": 2,
                    "direction": "tailwind",
                    "magnitude_note": "USD 185/MT 5-year ADD protects domestic producers",
                    "affected_clusters": ["china_supply"],
                    "time_horizon": "medium_1_3y",
                    "exact_quote": "Domestic phenol manufacturers gain pricing protection against predatory Chinese dumping",
                },
                {
                    "claim_id": "dgtr-phenol-down",
                    "sector": "Pharmaceuticals",
                    "sub_theme": "phenol_input_cost",
                    "value_chain_role": "downstream_user",
                    "mechanism": "import_tariff_qco",
                    "commitment_stage": 2,
                    "direction": "headwind",
                    "magnitude_note": "Downstream feedstock inflation",
                    "affected_clusters": ["china_supply"],
                    "time_horizon": "medium_1_3y",
                    "exact_quote": "downstream resin and pharma intermediate producers face higher feedstock costs",
                },
                {
                    "claim_id": "hallucinated-quote-claim",
                    "sector": "Manufacturing",
                    "sub_theme": "fake_subsidy",
                    "value_chain_role": "all",
                    "mechanism": "pli_subsidy",
                    "commitment_stage": 2,
                    "direction": "tailwind",
                    "magnitude_note": "Fake",
                    "exact_quote": "Government announced Rs 50,000 crore free grant in cash",
                },
                {
                    "claim_id": "bad-sector-claim",
                    "sector": "Space Crypto Mining",
                    "sub_theme": "invalid",
                    "value_chain_role": "all",
                    "mechanism": "capex_outlay",
                    "commitment_stage": 2,
                    "direction": "tailwind",
                    "magnitude_note": "Invalid sector",
                    "exact_quote": "imposed definitive anti-dumping duty of USD 185 per MT on phenol imports from China",
                },
            ]
        })

    claims = compile_release_to_claims(doc, chat_fn=fake_chat)
    assert len(claims) == 2
    by_id = {c.claim_id: c for c in claims}
    assert by_id["pib-dgtr-phenol-2026-dgtr-phenol-up"].sector == "Manufacturing"
    assert by_id["pib-dgtr-phenol-2026-dgtr-phenol-up"].value_chain_role == "upstream_producer"
    assert by_id["pib-dgtr-phenol-2026-dgtr-phenol-up"].direction == "tailwind"
    assert by_id["pib-dgtr-phenol-2026-dgtr-phenol-down"].sector == "Pharmaceuticals"
    assert by_id["pib-dgtr-phenol-2026-dgtr-phenol-down"].value_chain_role == "downstream_user"
    assert by_id["pib-dgtr-phenol-2026-dgtr-phenol-down"].direction == "headwind"
    assert "hallucinated-quote-claim" not in by_id
    assert "bad-sector-claim" not in by_id


def test_sync_cli_idempotency_and_end_to_end_snapshot_diagnostic(tmp_path: Path):
    claims_path = tmp_path / "policy_claims.yaml"
    starter = PolicyClaim(
        claim_id="starter-capmkts",
        doc_id="es:2026:ch3",
        source_type="economic_survey",
        published_date="2026-01-31",
        sector="Capital Markets",
        sub_theme="household_financialization",
        value_chain_role="domestic_platform",
        mechanism="developing_economy_scurve",
        commitment_stage=4,
        direction="tailwind",
        magnitude_note="Baseline structural thesis",
        exact_quote="Demat accounts and domestic SIP flows compound structurally.",
        time_horizon="structural_3_10y",
    )
    merge_and_save_policy_claims([starter], claims_path)

    pib_doc = PolicyReleaseDoc(
        doc_id="pib:2100455",
        source_type="pib",
        title="DAC approves Rs 79,000 crore Defence acquisition",
        url="https://pib.gov.in/PressReleasePage.aspx?PRID=2100455",
        published_date="2026-12-01",
        ministry_or_dept="Ministry of Defence",
        text=(
            "The Defence Acquisition Council accorded Acceptance of Necessity for indigenous radar "
            "and missile electronics worth Rs 79,000 crore."
        ),
    )

    chat_calls = 0

    def fake_fetch(_sources, _limit):
        return [pib_doc]

    def fake_chat(_messages, _model):
        nonlocal chat_calls
        chat_calls += 1
        return json.dumps({
            "claims": [
                {
                    "claim_id": "pib-2026-dac-aon",
                    "sector": "Defence",
                    "sub_theme": "indigenous_aon_orders",
                    "value_chain_role": "all",
                    "mechanism": "capex_outlay",
                    "commitment_stage": 3,
                    "direction": "tailwind",
                    "magnitude_note": "Rs 79,000 cr DAC AoN for domestic defence electronics",
                    "affected_clusters": ["govt_capex"],
                    "time_horizon": "medium_1_3y",
                    "exact_quote": "Acceptance of Necessity for indigenous radar and missile electronics worth Rs 79,000 crore",
                }
            ]
        })

    # Dry run compiles without writing to YAML
    rc_dry = run_sync_policy_claims(
        data_dir=tmp_path, dry_run=True, fetch_fn=fake_fetch, chat_fn=fake_chat
    )
    assert rc_dry == 0
    assert chat_calls == 1
    assert len(load_policy_claims(claims_path)) == 1

    # Real run merges Defence claim while keeping starter claim intact
    rc_save = run_sync_policy_claims(
        data_dir=tmp_path, dry_run=False, fetch_fn=fake_fetch, chat_fn=fake_chat
    )
    assert rc_save == 0
    assert chat_calls == 2
    saved = load_policy_claims(claims_path)
    assert {c.claim_id for c in saved} == {"starter-capmkts", "pib-2100455-pib-2026-dac-aon"}

    # Second run skips already-compiled doc_id without calling LLM again
    rc_repeat = run_sync_policy_claims(
        data_dir=tmp_path, dry_run=False, fetch_fn=fake_fetch, chat_fn=fake_chat
    )
    assert rc_repeat == 0
    assert chat_calls == 2

    # End-to-end: bundle + diagnose_portfolio reflect compiled Defence PolicyClaim
    (tmp_path / "house_policy_thesis.yaml").write_text("theses: []\n", encoding="utf-8")
    (tmp_path / "security_master.csv").write_text(
        "isin,symbol,name,canonical_sector,archetype\n"
        "INE263A01024,BEL,BHARAT ELECTRONICS LTD,Defence,defence_aero\n",
        encoding="utf-8",
    )
    bundle = build_bundle_from_local_state(
        None,
        data_dir=tmp_path,
        outputs_dir=tmp_path / "out",
        include_research_cache=False,
    )
    defence_view = bundle.sector_views["Defence"]
    assert any("79,000 cr" in q for q in defence_view.policy_citations)
    assert defence_view.rating == "BUY"

    resp = diagnose_portfolio(
        bundle,
        DiagnoseRequest(
            risk_band="medium",
            holdings=[
                DiagnoseHoldingIn(
                    isin="INE263A01024",
                    name="BHARAT ELECTRONICS LTD",
                    quantity=466,
                    buy_value=194_489.76,
                    current_value=191_735.70,
                )
            ],
        ),
    )
    assert len(resp.holdings) == 1
    assert resp.holdings[0].sector == "Defence"
    assert resp.holdings[0].archetype == "defence_aero"
    assert resp.holdings[0].status == "unscored_tail"
    assert resp.holdings[0].sleeve == "policy_cyclical"
