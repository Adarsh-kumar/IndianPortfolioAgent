from __future__ import annotations

import json

from indian_portfolio_agent.graph.company_workflow import verify_company_with_graph


def test_company_graph_injects_quant_pulse_survey_and_execution_trend():
    captured_planner_prompts = []

    def _planner(messages, model):
        captured_planner_prompts.append(messages[-1]["content"])
        return json.dumps({
            "promise_verification_plan": [
                {"claim_or_theme": "Zone-4 ramp vs WC stretch", "test_question": "Why did WC days reach 134d?"}
            ],
            "targeted_queries": ["Fineotex Chemical specialty chemicals margin compression FY27 concall"],
        })

    def _searcher(name, queries, brief):
        return "EBITDA margin fell 504 bps on China dumping, specialty niche holds 18% ROCE.", [
            {"url": "https://example.com/fcl", "title": "Q2 FY27 Transcript"}
        ]

    def _extractor(messages, model):
        return json.dumps({
            "isin": "INE045J01034",
            "name": "FINEOTEX CHEMICAL LIMITED",
            "sector": "Manufacturing",
            "rev_growth_yoy_pct": 12.0,  # stale web; indexed 181.51% must win!
            "qualification_score": 2,
            "qualification_evidence": "Global textile/specialty chemical approvals maintained.",
            "repeatability_score": 3,
            "repeatability_evidence": "Repeat specialty formulation contracts across Tier-1 mills.",
            "policy_promise_checks": [
                {"claim_or_theme": "Margin dumping vs mix shift", "status": "mixed", "evidence": "Specialty volume up while commoditized pricing dipped"}
            ],
            "summary": "Specialty mix cushions dumping headwinds.",
        })

    res = verify_company_with_graph(
        isin="INE045J01034",
        name="FINEOTEX CHEMICAL LIMITED",
        sector="Manufacturing",
        sub_sector="specialty_chemicals",
        value_chain_role="upstream_producer",
        indexed_metrics={"rev_growth_yoy_pct": 181.51, "roce_pct": 16.1, "cfo_inr_cr": -23.8, "wc_days": 134.2},
        quant_pulse_summary="MIXED (+2.0) — [IndiaQuant] IIP(2026-10) +4.7% YoY | NSDL FPI 90d ₹-2,310 Cr",
        survey_summary="EconSurvey 2026 (n=138): thrust=+29%, sentiment=+9.5",
        execution_trend={
            "trend_regime": "DETERIORATING",
            "dma_state": "BULLISH_50_ABOVE_200",
            "divergence_signal": "NARRATIVE_OUTRUNNING_NUMBERS",
            "detected_patterns": ["PROFITLESS_GROWTH", "SILENT_WC_STRETCH"],
            "evidence_notes": ["WC days stretched 85d -> 134d"],
        },
        claims=[],
        planner_chat_fn=_planner,
        search_fn=_searcher,
        extract_chat_fn=_extractor,
    )

    assert len(captured_planner_prompts) == 1
    prompt = captured_planner_prompts[0]
    assert "IndiaQuant" in prompt
    assert "EconSurvey 2026" in prompt
    assert "PROFITLESS_GROWTH" in prompt

    sc = res
    assert sc["data_mix"] == "mixed"
    assert sc["enrichment_tier"] == "cited_top250"
    assert sc["financial_ratios"]["rev_growth_yoy_pct"] == 181.51
    assert sc["dimensions"]["qualification"]["score"] == 2
    assert sc["dimensions"]["repeatability"]["score"] == 3
    assert sc["execution_trend"]["trend_regime"] == "DETERIORATING"
    assert len(sc["policy_promise_checks"]) == 1
