import pytest

from indian_portfolio_agent.analysis.company_scorecard import (
    COMPANY_WEIGHTS,
    apply_company_scorecard,
    assess_company_scorecard,
    company_position_cap_pct,
)


def dims(e=0, c=0, q=0, r=0, g=0, ro=0, text="FY26 Rev +30% YoY per filing"):
    def item(s):
        return {"score": s, "evidence": text if s else ""}

    return {
        "execution_growth": item(e),
        "cash_conversion": item(c),
        "qualification": item(q),
        "repeatability": item(r),
        "garp_valuation": item(g),
        "roce_discipline": item(ro),
    }


def test_weights_sum_to_100():
    assert sum(COMPANY_WEIGHTS.values()) == 100


def test_neuland_style_garp_compounder():
    # E=3*25 + C=2*20 + Q=3*15 + R=3*15 + G=2*15 + Ro=3*10 = (75+40+45+45+30+30)/3 = 88.33 -> 88.3
    a = assess_company_scorecard(dims(e=3, c=2, q=3, r=3, g=2, ro=3))
    assert a["learning_score"] == 88.3
    assert a["company_stage"] == 4
    assert a["company_stage_name"] == "GARP Compounder"
    assert a["company_cap_pct"] == 6.0
    assert a["broken_link_flags"] == []


def test_concord_style_value_trap_caps_garp_and_flags():
    # Raw G=3 is capped at 1 because E=1 <= 1.
    # (1*25 + 1*20 + 2*15 + 2*15 + 1*15 + 2*10) / 3 = 140 / 3 = 46.7
    a = assess_company_scorecard(dims(e=1, c=1, q=2, r=2, g=3, ro=2))
    assert a["dimensions"]["garp_valuation"]["score"] == 1
    assert a["learning_score"] == 46.7
    assert a["company_stage"] == 2
    assert a["company_cap_pct"] == 2.12  # stage 2 (2.5%) * 0.85 = 2.125 -> 2.12
    assert "value_trap_risk" in a["broken_link_flags"]
    assert "qual_without_cash" in a["broken_link_flags"]
    assert any("anti-value-trap" in n for n in a["scorecard_notes"])


def test_azad_style_qual_without_cash_holds_stage_at_2():
    # E=3, C=0, Q=3, R=3, G=1, Ro=2 -> (75+0+45+45+15+20)/3 = 66.7; C=0 blocks Stage 3
    a = assess_company_scorecard(dims(e=3, c=0, q=3, r=3, g=1, ro=2))
    assert a["learning_score"] == 66.7
    assert a["company_stage"] == 2
    assert a["company_cap_pct"] == 2.12
    assert a["broken_link_flags"] == ["qual_without_cash"]


def test_divis_style_priced_for_perfection_tightens_cap():
    # E=3, C=2, Q=3, R=3, G=0, Ro=3 -> (75+40+45+45+0+30)/3 = 78.3; G=0 blocks Stage 4
    a = assess_company_scorecard(dims(e=3, c=2, q=3, r=3, g=0, ro=3))
    assert a["learning_score"] == 78.3
    assert a["company_stage"] == 3
    # Stage 3 (4.0%) * 0.67 = 2.68%
    assert a["company_cap_pct"] == 2.68
    assert a["broken_link_flags"] == ["priced_for_perfection"]


def test_uncited_scores_are_capped_at_one():
    raw = dims(e=3, c=3, q=3, r=3, g=2, ro=3)
    raw["execution_growth"]["evidence"] = "   "
    a = assess_company_scorecard(raw)
    assert a["dimensions"]["execution_growth"]["score"] == 1
    assert a["company_stage"] == 2
    assert any("execution_growth" in n for n in a["scorecard_notes"])


@pytest.mark.parametrize("prov,factor,expected", [
    ("indexed", 0.85, 6.0),
    ("web", 0.85, 5.1),
    ("web", 1.0, 6.0),
])
def test_web_confidence_factor(prov, factor, expected):
    assert company_position_cap_pct(4, 2, provenance=prov, web_confidence_factor=factor) == expected


def test_apply_company_scorecard_normalizes_exposure_and_does_not_mutate():
    payload = {
        "isin": "INE794A01010",
        "name": "NEULAND LABS",
        "dimensions": dims(e=3, c=2, q=3, r=3, g=2, ro=3),
        "macro_exposure": {
            "export_revenue_pct": 82.4,
            "china_input_dependence": "Moderate",
            "macro_clusters": ["US_EXPORT", "china_supply", "invalid_tag"],
        },
    }
    snap = repr(payload)
    out = apply_company_scorecard(payload, provenance="web")
    assert repr(payload) == snap
    assert out["company_stage"] == 4
    assert out["provenance"] == "web"
    assert out["macro_exposure"]["macro_clusters"] == ["china_supply", "us_export"]
    assert out["macro_exposure"]["export_revenue_pct"] == 82.4


def test_archetype_gates_prevent_non_mfg_stage_zero_collapse():
    from indian_portfolio_agent.portfolio.grounding import derive_company_payload_from_metrics

    # Financial / capital markets (Motilal-like): ROE 22%, PAT +25%, GNPA 0.9%, fwd P/E 19x, qual=1 (no OEM/FDA)
    # Scores: E=3, C=3 (GNPA<=1.5), Q=1, R=2, G=3 (fwd PE<22), Ro=3 (ROE>=18)
    # learning_score = (75 + 60 + 15 + 30 + 45 + 30) / 3 = 255 / 3 = 85.0
    fin = derive_company_payload_from_metrics({
        "isin": "INE338I01027", "name": "MOTILAL OSWAL FIN LTD", "sector": "Capital Markets",
        "archetype": "financial_nbcf_markets",
        "rev_growth_yoy_pct": 18.0, "pat_growth_yoy_pct": 25.0,
        "roe_pct": 22.0, "gnpa_pct": 0.9, "pe_ratio": 22.0, "fwd_pe_ratio": 19.0,
        "qualification_score": 1, "repeatability_score": 2,
    })
    assert fin["learning_score"] == 85.0
    assert fin["company_stage"] == 4  # GARP Compounder (not collapsed to Stage 0 on missing OEM gate)
    assert "qual_without_cash" not in fin["broken_link_flags"]

    # Infra / EPC PSU (RailTel-like): OTB 3.2x -> R=3, Rev +28% -> E=3, CFO/EBITDA 0.86 & FCF>0 -> C=3, ROCE 20% -> Ro=3, fwd PE 21x -> G=3, Q=1 -> Stage 4
    psu = derive_company_payload_from_metrics({
        "isin": "INE0DD101019", "name": "RAILTEL CORP OF IND LTD", "sector": "Telecom",
        "archetype": "infra_epc_psu",
        "rev_growth_yoy_pct": 28.0, "pat_growth_yoy_pct": 22.0,
        "roce_pct": 20.0, "cfo_inr_cr": 300.0, "ebitda_inr_cr": 350.0, "fcf_inr_cr": 50.0,
        "order_book_to_bill": 3.2, "pe_ratio": 25.0, "fwd_pe_ratio": 21.0,
        "qualification_score": 1, "repeatability_score": 2,
    })
    assert psu["company_stage"] == 4

    # Consumer platform (Swiggy/Eternal-like): Rev +30% -> E=3, CFO>0 -> C=3, ROCE 16% -> Ro=2, R=2, fwd PE 55x -> G=0, Q=1 -> Stage 3
    plat = derive_company_payload_from_metrics({
        "isin": "INE758T01015", "name": "ETERNAL LIMITED", "sector": "Digital & IT Services",
        "archetype": "consumer_platform",
        "rev_growth_yoy_pct": 30.0, "pat_growth_yoy_pct": 18.0,
        "roce_pct": 16.0, "cfo_inr_cr": 600.0, "ebitda_inr_cr": 550.0, "fcf_inr_cr": 400.0,
        "wc_days": 15, "pe_ratio": 75.0, "fwd_pe_ratio": 55.0,
        "qualification_score": 1, "repeatability_score": 2,
    })
    assert plat["company_stage"] == 3
    assert plat["broken_link_flags"] == ["priced_for_perfection"]


def test_raw_metric_derivation_enforces_deterministic_execution_thresholds():
    from indian_portfolio_agent.portfolio.grounding import derive_company_payload_from_metrics

    # Amara Raja-style 7.6% rev growth, 5.0% EBITDA growth -> execution_growth MUST be 1 (not 3)
    # G=3 from fwd_ev=11.5 is capped to G=1 by the anti-value-trap rule when E<=1
    # Scores: E=1, C=3, Q=2, R=2, G=1, Ro=2 -> (25 + 60 + 30 + 30 + 15 + 20) / 3 = 180 / 3 = 60.0
    out = derive_company_payload_from_metrics({
        "isin": "INE885A01032", "name": "AMARA RAJA ENERGY MOB LTD", "sector": "Automotive",
        "rev_growth_yoy_pct": 7.6, "ebitda_growth_yoy_pct": 5.0,
        "roce_pct": 14.5, "cfo_inr_cr": 900.0, "ebitda_inr_cr": 1100.0, "fcf_inr_cr": 100.0,
        "wc_days": 45, "fwd_ev_ebitda": 11.5,
        "qualification_score": 2, "repeatability_score": 2,
    }, provenance="web")
    assert out["dimensions"]["execution_growth"]["score"] == 1
    assert out["dimensions"]["garp_valuation"]["score"] == 1
    assert out["learning_score"] == 60.0
    assert out["company_stage"] == 2
    assert out["provenance"] == "web"
