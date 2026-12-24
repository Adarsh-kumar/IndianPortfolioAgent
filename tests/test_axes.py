import json

import pytest

from indian_portfolio_agent.analysis.axes import (
    apply_axes,
    assess_macro_axes,
    enrich_record_axes,
    infer_lever_direction,
    infer_policy_lever,
    normalize_direction,
    normalize_lever,
)
from indian_portfolio_agent.analysis.evidence import apply_evidence
from indian_portfolio_agent.portfolio.sleeves import load_sector_views
from indian_portfolio_agent.retrieve.dossier import retrieve_sector_dossier


def axis_block(
    trade=0, reg=0, mon=0, fisc=0,
    text="BCD raised 10% -> 15% per Budget 2026",
):
    def item(score):
        return {"score": score, "evidence": text if score else ""}

    return {
        "trade_tariff": item(trade),
        "regulatory_pricing": item(reg),
        "monetary_credit": item(mon),
        "fiscal_demand": item(fisc),
    }


def test_normalize_helpers():
    assert normalize_lever("Import-Tariff QCO") == "import_tariff_qco"
    assert normalize_lever("unknown_thing") == "general"
    assert normalize_direction("HEADWIND") == "headwind"
    assert normalize_direction("weird") == "neutral"


@pytest.mark.parametrize("record,expected_lever", [
    ({"policy_area": "API Customs", "proposal": "Higher basic customs duty and anti-dumping duty on imports"}, "import_tariff_qco"),
    ({"policy_area": "Apparel", "proposal": "RoSCTL extended to boost merchandise export under FTA"}, "export_incentive_fta"),
    ({"policy_area": "Bulk Drugs", "proposal": "PLI scheme Rs 6,940 crore outlay disbursed"}, "pli_subsidy"),
    ({"policy_area": "NBFCs", "proposal": "RBI MPC cut repo rate and eased risk weight norms"}, "rbi_credit_rates"),
    ({"policy_area": "Consumer", "proposal": "GST rate rationalisation to fix inverted duty"}, "gst_taxation"),
    ({"policy_area": "Power Market", "proposal": "CERC market coupling regulatory order and price cap"}, "regulatory_price_control"),
    ({"policy_area": "Railways", "proposal": "Capital expenditure under PM Gati Shakti corridor"}, "capex_outlay"),
    ({"policy_area": "PSEs", "proposal": "Strategic disinvestment and IBC asset monetisation"}, "structural_reform"),
    ({"policy_area": "Misc", "proposal": "General sector commentary with no specific lever"}, "general"),
])
def test_infer_policy_lever_from_text(record, expected_lever):
    assert infer_policy_lever(record) == expected_lever


def test_explicit_lever_wins_and_enrich_does_not_mutate():
    rec = {"policy_area": "PLI", "policy_lever": "capex_outlay", "proposal": "Outlay boost"}
    snapshot = repr(rec)
    out = enrich_record_axes(rec)
    assert repr(rec) == snapshot
    assert out["policy_lever"] == "capex_outlay"
    assert out["lever_direction"] == "tailwind"


def test_infer_lever_direction_detects_mixed_and_headwind():
    assert infer_lever_direction({"challenges_mentioned": "Severe import dependence and bottleneck"}) == "headwind"
    assert infer_lever_direction({
        "proposal": "PLI incentive disbursed",
        "challenges_mentioned": "Regulatory delay and supply shortage",
    }) == "mixed"


def test_all_strong_tailwinds():
    a = assess_macro_axes(axis_block(2, 2, 2, 2))
    assert a["net_macro_score"] == 100.0
    assert a["axis_regime"] == "TAILWIND"
    assert a["axis_cap_multiplier"] == 1.0
    assert len(a["tailwind_axes"]) == 4
    assert a["headwind_axes"] == []


def test_weighted_arithmetic_and_regime_thresholds():
    # trade=25*(+2/2)=25, reg=30*(-1/2)=-15, mon=20*(0/2)=0, fisc=25*(+1/2)=12.5 => net = 22.5 (BALANCED)
    a = assess_macro_axes(axis_block(trade=2, reg=-1, mon=0, fisc=1))
    assert a["net_macro_score"] == 22.5
    assert a["axis_regime"] == "BALANCED"
    assert a["axis_cap_multiplier"] == 1.0
    assert a["tailwind_axes"] == ["trade_tariff", "fiscal_demand"]
    assert a["headwind_axes"] == ["regulatory_pricing"]


def test_headwind_regime_and_severe_headwind_penalties():
    # trade=25*(-2/2)=-25, reg=30*(+1/2)=+15, mon=20*(+1/2)=+10, fisc=25*(0)=0 => net = 0.0, 1 severe -> 0.75x
    one_severe = assess_macro_axes(axis_block(trade=-2, reg=1, mon=1, fisc=0))
    assert one_severe["net_macro_score"] == 0.0
    assert one_severe["axis_cap_multiplier"] == 0.75

    # Two severe (-2) headwinds even if others +2 => net = 25*(2/2)+30*(-2/2)+20*(-2/2)+25*(2/2) = 0.0 -> 0.5x
    two_severe = assess_macro_axes(axis_block(trade=2, reg=-2, mon=-2, fisc=2))
    assert two_severe["axis_cap_multiplier"] == 0.5

    # Net <= -25 -> HEADWIND -> 0.5x
    # trade=25*(-1/2)=-12.5, reg=30*(-1/2)=-15, mon=0, fisc=0 => -27.5
    hw = assess_macro_axes(axis_block(trade=-1, reg=-1, mon=0, fisc=0))
    assert hw["net_macro_score"] == -27.5
    assert hw["axis_regime"] == "HEADWIND"
    assert hw["axis_cap_multiplier"] == 0.5


def test_uncited_nonzero_axis_is_reset_to_zero():
    raw = axis_block(trade=2, reg=-2, mon=1, fisc=1)
    raw["trade_tariff"]["evidence"] = "   "
    raw["regulatory_pricing"]["evidence"] = ""
    a = assess_macro_axes(raw)
    assert a["macro_axes"]["trade_tariff"]["score"] == 0
    assert a["macro_axes"]["regulatory_pricing"]["score"] == 0
    assert any("trade_tariff" in n for n in a["axis_notes"])
    assert any("regulatory_pricing" in n for n in a["axis_notes"])


def test_bad_axis_scores_are_clamped_and_missing_block_is_neutral():
    raw = axis_block()
    raw["trade_tariff"] = {"score": 99, "evidence": "Tariff cut"}
    raw["regulatory_pricing"] = {"score": "-5", "evidence": "Price cap"}
    raw["monetary_credit"] = {"score": True, "evidence": "Rate cut"}
    raw["fiscal_demand"] = {"score": None, "evidence": "Budget"}
    a = assess_macro_axes(raw)
    assert a["macro_axes"]["trade_tariff"]["score"] == 2
    assert a["macro_axes"]["regulatory_pricing"]["score"] == -2
    assert a["macro_axes"]["monetary_credit"]["score"] == 0
    assert a["macro_axes"]["fiscal_demand"]["score"] == 0

    missing = assess_macro_axes(None)
    assert missing["net_macro_score"] == 0.0
    assert missing["axis_regime"] == "BALANCED"
    assert missing["axis_cap_multiplier"] == 1.0
    assert missing["axis_notes"]


def test_apply_axes_tightens_evidence_position_cap():
    # Stage 4 BUY HIGH -> base 6.0%; HEADWIND (0.5x) -> 3.0%
    analysis = {
        "sector": "Capital Markets",
        "rating": "BUY",
        "confidence": "HIGH",
        "evidence": {
            "policy": {"score": 3, "evidence": "SEBI"},
            "funding": {"score": 3, "evidence": "Capex"},
            "conversion": {"score": 3, "evidence": "Volumes"},
            "earnings": {"score": 2, "evidence": "PAT +20%"},
        },
        "macro_axes": axis_block(trade=-1, reg=-2, mon=0, fisc=0),
    }
    out = apply_axes(apply_evidence(analysis))
    assert out["base_position_pct"] == 6.0
    assert out["axis_cap_multiplier"] == 0.5
    assert out["max_position_pct"] == 3.0


def test_dossier_renders_policy_levers():
    class FakeCol:
        def get(self, where=None, include=None):
            rec = {
                "record_id": "REC-1",
                "sector": "Pharmaceuticals",
                "doc_type": "economic_survey",
                "year": 2025,
                "policy_area": "API Customs",
                "proposal": "Higher basic customs duty on imported bulk drugs",
                "challenges_mentioned": "Import dependence bottleneck",
            }
            return {"ids": ["REC-1"], "metadatas": [{"full_record": json.dumps(rec)}]}

    text, records = retrieve_sector_dossier("Pharmaceuticals", FakeCol())
    assert "Policy levers: import_tariff_qco: 1" in text
    assert "import_tariff_qco (headwind)" in text
    assert len(records) == 1


def test_sleeves_loader_reads_axis_fields(tmp_path):
    (tmp_path / "RUN-20261209000000.json").write_text(
        json.dumps({
            "sector_deep_dives": {
                "Capital Markets": {
                    "rating": "BUY",
                    "confidence": "HIGH",
                    "evidence_stage": 4,
                    "max_position_pct": 3.0,
                    "axis_regime": "HEADWIND",
                    "net_macro_score": -27.5,
                    "headwind_axes": ["trade_tariff", "regulatory_pricing"],
                }
            }
        }),
        encoding="utf-8",
    )
    views = load_sector_views(tmp_path)
    v = views["Capital Markets"]
    assert v.axis_regime == "HEADWIND"
    assert v.net_macro_score == -27.5
    assert v.headwind_axes == ("trade_tariff", "regulatory_pricing")
