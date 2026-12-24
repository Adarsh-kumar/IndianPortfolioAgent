from __future__ import annotations

import json

from indian_portfolio_agent.analysis.policy_claims import HousePolicyThesis, PolicyClaim
from indian_portfolio_agent.analysis.policy_context import (
    build_company_policy_context,
    build_default_company_queries,
    format_policy_context_brief,
)
from indian_portfolio_agent.graph.company_workflow import verify_company_with_graph


def _sample_claims() -> list[PolicyClaim]:
    return [
        PolicyClaim(
            claim_id="dgtr-chem-up",
            doc_id="pib:dgtr1",
            source_type="dgtr",
            published_date="2026-10-10",
            sector="Manufacturing",
            sub_theme="chemical_anti_dumping",
            value_chain_role="upstream_producer",
            mechanism="import_tariff_qco",
            commitment_stage=2,
            direction="tailwind",
            magnitude_note="ADD protects domestic benzene/phenol producers",
            exact_quote="Anti-dumping duty protects domestic upstream chemical manufacturers.",
            affected_clusters=("china_supply",),
            time_horizon="medium_1_3y",
        ),
        PolicyClaim(
            claim_id="dgtr-chem-down",
            doc_id="pib:dgtr1",
            source_type="dgtr",
            published_date="2026-10-10",
            sector="Manufacturing",
            sub_theme="chemical_anti_dumping",
            value_chain_role="downstream_user",
            mechanism="import_tariff_qco",
            commitment_stage=2,
            direction="headwind",
            magnitude_note="Higher feedstock cost for downstream users",
            exact_quote="Downstream converters face higher feedstock costs.",
            affected_clusters=("china_supply",),
            time_horizon="medium_1_3y",
        ),
        PolicyClaim(
            claim_id="budget-grid-capex",
            doc_id="budget:2026:rdss",
            source_type="budget",
            published_date="2026-07-23",
            sector="Energy & Power",
            sub_theme="rdss_grid_smart_meters",
            value_chain_role="all",
            mechanism="capex_outlay",
            commitment_stage=3,
            direction="tailwind",
            magnitude_note="Rs 28,000 cr RDSS grid & smart-meter outlay",
            exact_quote="Expanded RDSS allocations for distribution strengthening and smart meters.",
            affected_clusters=("govt_capex",),
            time_horizon="medium_1_3y",
        ),
    ]


def test_policy_context_differentiates_sub_sectors_and_value_chain_roles():
    claims = _sample_claims()
    thesis = HousePolicyThesis(
        sector="Manufacturing",
        structural_theme="SECULAR_TAILWIND",
        structural_score=45.0,
        thesis_name="China+1 Specialty Chemistry & Electronics",
        rationale="Global supply chains diversifying to qualified Indian plants.",
    )

    aarti_ctx = build_company_policy_context(
        isin="INE769A01020",
        name="AARTI INDUSTRIES LTD",
        canonical_sector="Manufacturing",
        sub_sector="specialty_chemicals",
        value_chain_role="upstream_producer",
        archetype="complex_mfg_pharma",
        claims=claims,
        house_thesis=thesis,
        indexed_metrics={"rev_growth_yoy_pct": 18.0, "roce_pct": 11.2, "pe_ratio": 34.0},
        as_of_date="2026-12-20",
    )

    bound_ids = [c.claim_id for c in aarti_ctx.bound_claims]
    assert "dgtr-chem-up" in bound_ids
    assert "dgtr-chem-down" not in bound_ids  # downstream headwind filtered out for upstream producer
    assert aarti_ctx.sub_sector == "specialty_chemicals"
    assert "rev_growth_yoy_pct" not in aarti_ctx.missing_metric_keys
    assert "cfo_inr_cr" in aarti_ctx.missing_metric_keys

    queries = build_default_company_queries(aarti_ctx)
    assert len(queries) == 3
    assert all("AARTI INDUSTRIES LTD" in q for q in queries)
    assert any("chemical anti dumping" in q.lower() for q in queries)

    # Same canonical sector ("Manufacturing"), completely different sub-sector & checkpoints for ABB/grid
    abb_ctx = build_company_policy_context(
        isin="INE117A01022",
        name="ABB India Ltd.",
        canonical_sector="Manufacturing",
        sub_sector="capital_goods_grid_power",
        value_chain_role="upstream_producer",
        archetype="complex_mfg_pharma",
        claims=claims,
        house_thesis=thesis,
        as_of_date="2026-12-20",
    )
    assert abb_ctx.verification_focus != aarti_ctx.verification_focus
    assert any(c.claim_id == "budget-grid-capex" for c in abb_ctx.bound_claims)
    brief = format_policy_context_brief(abb_ctx)
    assert "Power T&D Grid Equipment" in brief
    assert "RDSS allocations" in brief


def test_langgraph_company_verification_runs_targeted_queries_and_preserves_indexed_truth():
    captured_planner_prompts: list[str] = []
    captured_search_queries: list[str] = []

    def fake_planner(messages, _model):
        captured_planner_prompts.append(messages[-1]["content"])
        return json.dumps({
            "promise_verification_plan": [
                {
                    "claim_or_theme": "dgtr-chem-up",
                    "test_question": "Did Zone-IV MPP ramp and domestic spreads expand despite Chinese dumping?",
                }
            ],
            "targeted_queries": [
                "AARTI INDUSTRIES LTD Zone-IV MPP utilisation Q2 FY27 concall",
                "AARTI INDUSTRIES LTD anti dumping duty phenol benzene spreads 2026",
            ],
        })

    def fake_search(_name, queries, _brief):
        captured_search_queries.extend(queries)
        return (
            "Q2 FY27 concall: Zone-IV MPP commissioned, CFO Rs 620 Cr vs EBITDA Rs 980 Cr, "
            "ROCE 14.5%, forward EV/EBITDA 18.2x, repeating LTSA customer ramp underway.",
            [{"url": "https://screener.in/company/AARTIIND/", "title": "Screener Aarti"}],
        )

    def fake_extractor(_messages, _model):
        return json.dumps({
            "as_of_date": "2026-11-12",
            "rev_growth_yoy_pct": 12.0,   # Intentionally lower than indexed 22.0 to assert indexed wins
            "ebitda_growth_yoy_pct": 26.0,
            "pat_growth_yoy_pct": 24.0,
            "roce_pct": 14.5,
            "roe_pct": 13.0,
            "cfo_inr_cr": 620.0,
            "ebitda_inr_cr": 980.0,
            "fcf_inr_cr": 180.0,
            "wc_days": 78,
            "ltm_ev_ebitda": 21.0,
            "fwd_ev_ebitda": 18.2,
            "pe_ratio": 32.0,
            "qualification_score": 2,
            "qualification_evidence": "Multi-step chemistry qualification with Zone-IV MPP commercialized",
            "repeatability_score": 2,
            "repeatability_evidence": "Repeat take-or-pay and long-term global customer contracts",
            "policy_promise_checks": [
                {
                    "claim_or_theme": "dgtr-chem-up",
                    "status": "mixed",
                    "evidence": "Domestic spreads stabilized with ADD while Zone-IV utilization is still ramping.",
                }
            ],
            "macro_clusters": ["china_supply", "us_export"],
            "summary": "Zone-IV ramping with improving operating leverage and stable CFO.",
        })

    scorecard = verify_company_with_graph(
        isin="INE769A01020",
        name="AARTI INDUSTRIES LTD",
        sector="Manufacturing",
        sub_sector="specialty_chemicals",
        value_chain_role="upstream_producer",
        archetype="complex_mfg_pharma",
        allow_web=True,
        indexed_metrics={"rev_growth_yoy_pct": 22.0},
        claims=_sample_claims(),
        as_of_date="2026-12-20",
        planner_chat_fn=fake_planner,
        search_fn=fake_search,
        extract_chat_fn=fake_extractor,
    )

    assert len(captured_planner_prompts) == 1
    assert "Already Grounded Numeric Metrics" in captured_planner_prompts[0]
    assert "rev_growth_yoy_pct=22.0" in captured_planner_prompts[0]
    assert captured_search_queries == [
        "AARTI INDUSTRIES LTD Zone-IV MPP utilisation Q2 FY27 concall",
        "AARTI INDUSTRIES LTD anti dumping duty phenol benzene spreads 2026",
    ]
    # Indexed metric overrides web-extracted rev_growth_yoy_pct (22.0 vs 12.0)
    assert scorecard["raw_metrics"]["rev_growth_yoy_pct"] == 22.0
    assert scorecard["sub_sector"] == "specialty_chemicals"
    assert scorecard["value_chain_role"] == "upstream_producer"
    assert scorecard["provenance"] == "indexed"
    assert scorecard["data_mix"] == "mixed"
    assert scorecard["company_stage"] >= 2
    assert scorecard["policy_promise_checks"][0]["status"] == "mixed"
    assert any(c["claim_id"] == "dgtr-chem-up" for c in scorecard["bound_policy_claims"])


def test_langgraph_company_verification_offline_skips_web_calls():
    def should_not_be_called(*_args, **_kwargs):
        raise AssertionError("External planner/search should not run when allow_web=False")

    scorecard = verify_company_with_graph(
        isin="INE263A01024",
        name="BHARAT ELECTRONICS LTD",
        sector="Defence",
        sub_sector="defence_aerospace",
        value_chain_role="domestic_platform",
        archetype="infra_epc_psu",
        allow_web=False,
        indexed_metrics={
            "rev_growth_yoy_pct": 26.0,
            "ebitda_growth_yoy_pct": 29.0,
            "roce_pct": 31.0,
            "cfo_inr_cr": 3200.0,
            "ebitda_inr_cr": 4100.0,
            "wc_days": 95,
            "ltm_ev_ebitda": 24.0,
            "order_book_to_bill": 3.4,
        },
        claims=_sample_claims(),
        as_of_date="2026-12-20",
        planner_chat_fn=should_not_be_called,
        search_fn=should_not_be_called,
        extract_chat_fn=should_not_be_called,
    )

    assert scorecard["provenance"] == "indexed"
    assert scorecard["sub_sector"] == "defence_aerospace"
    assert scorecard["company_stage"] == 4
    assert len(scorecard["targeted_queries"]) >= 2


def test_analyst_query_config_tunes_company_subsector_and_sector_queries(tmp_path, monkeypatch):
    from pathlib import Path
    from types import SimpleNamespace
    from indian_portfolio_agent.analysis.policy_context import load_analyst_query_config
    from indian_portfolio_agent.graph import nodes as sector_nodes
    from indian_portfolio_agent.graph.state import create_initial_state

    cfg_path = tmp_path / "analyst_query_config.yaml"
    cfg_path.write_text(
        """
sectors:
  Capital Markets:
    extra_focus:
      - "Monitor Star MF vs derivatives revenue mix"
    query_templates:
      - "India {sector} SEBI weekly expiry impact ADTO vs SIP {year}"

sub_sectors:
  specialty_chemicals:
    label: "Specialty Chem Custom"
    default_clusters: ["china_supply"]
    verification_focus:
      - "Custom sub-sector check"
    query_templates:
      - "{name} fluorochemicals {claim_theme} utilisation {year}"

companies:
  INE769A01020:
    verification_focus:
      - "Track Zone-IV net debt ramp"
    custom_queries:
      - "Aarti Industries custom pinned Zone-IV query {year}"
""",
        encoding="utf-8",
    )

    cfg = load_analyst_query_config(cfg_path)
    ctx = build_company_policy_context(
        isin="INE769A01020",
        name="AARTI INDUSTRIES LTD",
        canonical_sector="Manufacturing",
        sub_sector="specialty_chemicals",
        value_chain_role="upstream_producer",
        claims=_sample_claims(),
        as_of_date="2026-12-21",
        analyst_config=cfg,
    )
    assert ctx.sub_sector_label == "Specialty Chem Custom"
    assert ctx.verification_focus[0] == "Track Zone-IV net debt ramp"
    assert ctx.custom_queries == ("Aarti Industries custom pinned Zone-IV query 2026",)
    assert ctx.sub_sector_queries == (
        "AARTI INDUSTRIES LTD fluorochemicals chemical anti dumping utilisation 2026",
    )

    # Pinned custom query overrides/precedes LLM proposals during graph execution
    captured_queries: list[str] = []

    def fake_planner(_messages, _model):
        return json.dumps({
            "promise_verification_plan": [],
            "targeted_queries": ["LLM generic follow up query"],
        })

    def fake_search(_name, queries, _brief):
        captured_queries.extend(queries)
        return ("Findings", [])

    def fake_extract(_messages, _model):
        return json.dumps({"rev_growth_yoy_pct": 16.0})

    scorecard = verify_company_with_graph(
        isin="INE769A01020",
        name="AARTI INDUSTRIES LTD",
        sector="Manufacturing",
        allow_web=True,
        claims=_sample_claims(),
        analyst_config=cfg,
        as_of_date="2026-12-21",
        planner_chat_fn=fake_planner,
        search_fn=fake_search,
        extract_chat_fn=fake_extract,
    )
    assert captured_queries[0] == "Aarti Industries custom pinned Zone-IV query 2026"
    assert "LLM generic follow up query" in captured_queries
    assert scorecard["targeted_queries"] == captured_queries

    # Sector gap_analysis_node picks up sectors[Capital Markets].query_templates
    (tmp_path / "house_policy_thesis.yaml").write_text("theses: []\n", encoding="utf-8")
    (tmp_path / "policy_claims.yaml").write_text("claims: []\n", encoding="utf-8")
    monkeypatch.setattr(sector_nodes, "ensure_dirs", lambda: SimpleNamespace(data_dir=tmp_path))
    monkeypatch.setattr(sector_nodes, "open_records_collection", lambda: (_ for _ in ()).throw(RuntimeError("no chroma")))

    st = create_initial_state(as_of_date="2026-12-21", sector_universe=["Capital Markets"])
    ga = sector_nodes.gap_analysis_node(st)
    qs = ga["gap_analysis"]["Capital Markets"]["targeted_queries"]
    assert qs[0] == "India Capital Markets SEBI weekly expiry impact ADTO vs SIP 2026"
