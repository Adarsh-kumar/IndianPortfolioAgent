import pytest

from indian_portfolio_agent.analysis.evidence import (
    apply_evidence,
    assess_evidence,
    position_cap_pct,
)


def block(policy=0, funding=0, conversion=0, earnings=0, text="₹1,000 cr disbursed per PIB"):
    def dim(score):
        return {"score": score, "evidence": text if score else ""}
    return {
        "policy": dim(policy), "funding": dim(funding),
        "conversion": dim(conversion), "earnings": dim(earnings),
    }


def test_all_strong_is_stage_4_and_100():
    a = assess_evidence(block(3, 3, 3, 3))
    assert a["evidence_stage"] == 4
    assert a["stage_name"] == "Earnings confirmed"
    assert a["execution_score"] == 100.0


def test_a_weak_middle_stage_blocks_later_ones():
    # earnings look strong but conversion is only weak: stage stops at 2
    a = assess_evidence(block(3, 3, 1, 3))
    assert a["evidence_stage"] == 2


def test_weak_first_stage_means_stage_zero():
    assert assess_evidence(block(1, 3, 3, 3))["evidence_stage"] == 0


def test_score_without_cited_evidence_is_capped_at_one():
    raw = block(3, 3, 3, 0)
    raw["funding"]["evidence"] = "   "
    a = assess_evidence(raw)
    assert a["evidence"]["funding"]["score"] == 1
    assert a["evidence_stage"] == 1
    assert any("funding" in n for n in a["stage_notes"])


def test_execution_score_is_weighted():
    # 10*(3/3) + 25*(2/3) + 30*(1/3) + 35*0 = 36.67
    assert assess_evidence(block(3, 2, 1, 0))["execution_score"] == 36.7


@pytest.mark.parametrize("junk", [None, "high", 5, [], {}])
def test_missing_or_malformed_block_is_stage_zero(junk):
    a = assess_evidence(junk)
    assert a["evidence_stage"] == 0 and a["execution_score"] == 0.0
    assert a["stage_notes"]


def test_bad_scores_are_coerced_not_trusted():
    raw = block(3, 3, 3, 3)
    raw["policy"]["score"] = 99        # clamped to 3
    raw["funding"]["score"] = "2"      # numeric string accepted
    raw["conversion"]["score"] = True  # bool is not a score
    raw["earnings"]["score"] = None
    a = assess_evidence(raw)
    assert a["evidence"]["policy"]["score"] == 3
    assert a["evidence"]["funding"]["score"] == 2
    assert a["evidence"]["conversion"]["score"] == 0
    assert a["evidence"]["earnings"]["score"] == 0
    assert a["evidence_stage"] == 2


@pytest.mark.parametrize("stage,rating,conf,expected", [
    (3, "BUY", "HIGH", 4.0),
    (3, "BUY", "MEDIUM", 3.0),
    (4, "STRONG_BUY", "HIGH", 6.0),
    (4, "HOLD", "LOW", 1.5),
    (4, "AVOID", "HIGH", 0.0),
    (0, "BUY", "HIGH", 0.0),
    (4, "SOMETHING_NEW", "HIGH", 3.0),  # unknown rating -> 0.5 factor
    (None, "BUY", "HIGH", 0.0),
])
def test_position_cap(stage, rating, conf, expected):
    assert position_cap_pct(stage, rating, conf) == expected


def test_apply_evidence_adds_fields_and_does_not_mutate():
    original = {"sector": "Defence", "rating": "BUY", "confidence": "HIGH",
                "evidence": block(3, 3, 3, 0)}
    snapshot = repr(original)
    out = apply_evidence(original)
    assert repr(original) == snapshot
    assert out["evidence_stage"] == 3 and out["max_position_pct"] == 4.0
    assert out["sector"] == "Defence"
