from __future__ import annotations

import json
from pathlib import Path

from indian_portfolio_agent.analysis.macro_regime import (
    GlobalMacroSnapshot,
    IndicatorPoint,
    assess_macro_regime,
)
from indian_portfolio_agent.analysis.policy_claims import (
    HousePolicyThesis,
    PolicyClaim,
    score_sector_policy,
)
from indian_portfolio_agent.analysis.sector_matrix import derive_sector_views
from indian_portfolio_agent.analysis.survey_sentiment import (
    compile_survey_sentiment_from_records,
    load_survey_sentiment,
    save_survey_sentiment,
)
from indian_portfolio_agent.portfolio.sleeves import SectorView
from indian_portfolio_agent.portfolio.snapshot_store import build_bundle_from_local_state


def test_survey_sentiment_compiler_tracks_friction_and_reg_curbs(tmp_path: Path):
    records = [
        {
            "canonical_sector": "Banking & Finance",
            "year": 2026,
            "lever_direction": "tailwind",
            "policy_lever": "rbi_credit_rates",
            "full_record": json.dumps({
                "challenges_mentioned": "Liquidity transmission lag and unsecured credit stress remain key risks.",
                "prior_execution_status": "Tight liquidity corridor slowing MSME credit flow",
            }),
        },
        {
            "canonical_sector": "Banking & Finance",
            "year": 2025,
            "lever_direction": "headwind",
            "policy_lever": "regulatory_price_control",
            "full_record": json.dumps({
                "challenges_mentioned": "Higher risk weights tightened NBFC funding access.",
                "prior_execution_status": "Compliance norms tightened",
            }),
        },
        {
            "canonical_sector": "Automotive",
            "year": 2026,
            "lever_direction": "tailwind",
            "policy_lever": "pli_subsidy",
            "full_record": json.dumps({
                "challenges_mentioned": "N/A",
                "prior_execution_status": "EV PLI incentives disbursed on schedule",
            }),
        },
    ]

    compiled = compile_survey_sentiment_from_records(records)
    assert set(compiled.keys()) == {"Automotive", "Banking & Finance"}

    bfsi = compiled["Banking & Finance"]
    assert bfsi.reg_curb_share == 1.0
    assert bfsi.survey_reg_bias == -1
    assert bfsi.sentiment_score < 0.0

    auto = compiled["Automotive"]
    assert auto.net_thrust_pct == 100.0
    assert auto.friction_ratio == 0.0
    assert auto.survey_fiscal_bias == 1
    assert auto.sentiment_score == 100.0

    dest = tmp_path / "economic_survey_sentiment.yaml"
    save_survey_sentiment(compiled, dest)
    reloaded = load_survey_sentiment(dest)
    assert reloaded["Banking & Finance"].survey_reg_bias == -1
    assert reloaded["Automotive"].sentiment_score == 100.0


def test_calibrated_matrix_returns_hold_on_flat_macro_and_downgrades_on_rbi_hike():
    neutral_snap = GlobalMacroSnapshot(
        as_of_date="2026-12-21",
        us_10y_yield_pct=IndicatorPoint(4.98),
        in_10y_yield_pct=IndicatorPoint(6.70),  # narrow spread < 200 -> TIGHT_NARROW_CARRY
        brent_crude_usd=IndicatorPoint(87.8),   # elevated crude -> INPUT_INFLATION
        india_mfg_pmi=IndicatorPoint(53.0),     # steady
    )
    assess = assess_macro_regime(neutral_snap)
    survey = compile_survey_sentiment_from_records([
        {
            "canonical_sector": "Banking & Finance",
            "year": 2026,
            "lever_direction": "neutral",
            "policy_lever": "rbi_credit_rates",
            "full_record": json.dumps({"challenges_mentioned": "Tight liquidity and high funding cost"}),
        },
    ])
    views = derive_sector_views(neutral_snap, assess, survey_sentiments=survey)

    # Flat/neutral Manufacturing (net_macro == 0) should be HOLD, not auto-BUY
    assert views["Manufacturing"].rating == "HOLD"

    # Banking & Finance under Survey reg_bias=-1 + narrow carry + high Brent should be HOLD or CAUTIOUS
    assert views["Banking & Finance"].rating in {"HOLD", "CAUTIOUS"}

    # Reconciling Banking & Finance with House Thesis + active RBI 50 bps hike still keeps rating <= HOLD
    thesis = HousePolicyThesis(
        sector="Banking & Finance",
        structural_theme="SECULAR_TAILWIND",
        structural_score=45.0,
        thesis_name="Credit Deepening",
        rationale="Balance-sheet health",
    )
    rbi_hike = PolicyClaim(
        "rbi-hike", "rbi:64117", "rbi", "2026-12-04",
        "Banking & Finance", "repo_hike", "all", "rbi_credit_rates",
        2, "headwind", "Repo hiked 50 bps to 6.00%", "MPC raised repo rate by 50 bps",
        time_horizon="cyclical_6_18m",
    )
    reconciled = score_sector_policy(
        "Banking & Finance",
        [rbi_hike],
        thesis,
        SectorView("Banking & Finance", 4, "BUY", "HIGH", 6.0, axis_regime="BALANCED", net_macro_score=-10.0),
        as_of_date="2026-12-21",
        survey_sentiment=survey["Banking & Finance"],
    )
    assert reconciled.axis_regime == "HEADWIND"
    assert reconciled.rating == "HOLD"
    assert reconciled.max_position_pct <= 3.0
    assert any("[EconSurvey" in c for c in reconciled.policy_citations)


def test_snapshot_store_ignores_stale_output_overrides_by_default(tmp_path: Path):
    # Plant a stale over-optimistic RUN-*.json override in outputs/
    out_dir = tmp_path / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "RUN-20261209000000.json").write_text(
        json.dumps({
            "sector_deep_dives": {
                "Manufacturing": {
                    "evidence_stage": 4,
                    "rating": "STRONG_BUY",
                    "confidence": "HIGH",
                    "max_position_pct": 6.0,
                    "axis_regime": "TAILWIND",
                    "net_macro_score": 88.0,
                }
            }
        }),
        encoding="utf-8",
    )
    (tmp_path / "security_master.csv").write_text("isin,symbol,name,canonical_sector,archetype\n", encoding="utf-8")
    (tmp_path / "house_policy_thesis.yaml").write_text("theses: []\n", encoding="utf-8")
    (tmp_path / "policy_claims.yaml").write_text("claims: []\n", encoding="utf-8")

    bundle = build_bundle_from_local_state(
        None,
        data_dir=tmp_path,
        outputs_dir=out_dir,
        include_research_cache=False,
    )
    # Default deterministic mode ignores stale RUN-20261209 override (rating should be HOLD, not STRONG_BUY +88)
    assert bundle.sector_views["Manufacturing"].rating == "HOLD"
    assert bundle.sector_views["Manufacturing"].run_id != "RUN-20261209000000"
