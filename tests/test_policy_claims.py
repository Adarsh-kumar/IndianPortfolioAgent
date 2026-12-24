from __future__ import annotations

import pytest

from indian_portfolio_agent.analysis.policy_claims import (
    HousePolicyThesis,
    PolicyClaim,
    active_claims_as_of,
    compute_claim_weight,
    load_house_policy_theses,
    load_policy_claims,
    score_sector_policy,
    validate_policy_claim,
)
from indian_portfolio_agent.portfolio.allocation import StrategyProfile
from indian_portfolio_agent.portfolio.grounding import derive_company_payload_from_metrics
from indian_portfolio_agent.portfolio.growth_alignment import (
    CompanyView,
    GrowthHoldingIn,
    classify_growth_sleeve,
)
from indian_portfolio_agent.portfolio.sleeves import SectorView


def test_validate_policy_claim_enforces_citations_and_dates():
    with pytest.raises(ValueError, match="published_date"):
        validate_policy_claim({"sector": "Capital Markets", "mechanism": "capex_outlay", "exact_quote": "q"})
    with pytest.raises(ValueError, match="exact_quote"):
        validate_policy_claim({"sector": "Capital Markets", "published_date": "2026-10-01", "mechanism": "capex_outlay"})
    with pytest.raises(ValueError, match="value_chain_role"):
        validate_policy_claim({
            "sector": "Manufacturing",
            "published_date": "2026-10-01",
            "mechanism": "import_tariff_qco",
            "value_chain_role": "invalid_role",
            "exact_quote": "ADD imposed",
        })


def test_active_claims_lookahead_expiry_and_supersession():
    claims = [
        PolicyClaim("c1", "rbi23", "rbi", "2023-11-16", "Banking & Finance", "risk_weight", "all", "rbi_credit_rates", 2, "headwind", "Raised risk weights", "RBI raised risk weight to 125%"),
        PolicyClaim("c2", "rbi26", "rbi", "2026-06-01", "Banking & Finance", "risk_weight", "all", "rbi_credit_rates", 2, "tailwind", "Normalized risk weights", "RBI rolled back excess risk weight"),
        PolicyClaim("c3", "exp", "dgtr", "2025-01-01", "Manufacturing", "phenol_add", "upstream_producer", "import_tariff_qco", 2, "tailwind", "1yr ADD", "Expired duty", valid_until="2025-12-31"),
        PolicyClaim("c4", "future", "pib", "2027-02-01", "Defence", "aon", "all", "capex_outlay", 3, "tailwind", "Future AoN", "Future quote"),
    ]
    active = active_claims_as_of(claims, "2026-12-20")
    ids = [c.claim_id for c in active]
    # c1 superseded by c2 (same slot); c3 expired; c4 is after as_of_date -> only c2 remains
    assert ids == ["c2"]


def test_claim_weights_and_upstream_vs_downstream_role_filtering():
    s1 = PolicyClaim("s1", "niti", "niti", "2026-12-20", "Manufacturing", "chem", "all", "capex_outlay", 1, "tailwind", "Intent", "Quote")
    s4 = PolicyClaim("s4", "es", "economic_survey", "2025-01-31", "Capital Markets", "fin", "domestic_platform", "developing_economy_scurve", 4, "tailwind", "Outcome", "Quote", time_horizon="structural_3_10y")
    assert compute_claim_weight(s1, "2026-12-20") == 0.25
    assert compute_claim_weight(s4, "2026-12-20") == 1.0  # structural_3_10y stage>=2 does not decay

    up = PolicyClaim("u1", "dgtr", "dgtr", "2026-10-01", "Manufacturing", "phenol", "upstream_producer", "import_tariff_qco", 2, "tailwind", "ADD helps producer", "ADD duty")
    down = PolicyClaim("d1", "dgtr", "dgtr", "2026-10-01", "Manufacturing", "phenol", "downstream_user", "import_tariff_qco", 2, "headwind", "ADD raises input cost", "ADD duty")
    cyc = SectorView("Manufacturing", 3, "BUY", "MEDIUM", 4.5, axis_regime="BALANCED", net_macro_score=0.0)

    v_up = score_sector_policy("Manufacturing", [up, down], None, cyc, as_of_date="2026-12-20", role_filter="upstream_producer")
    v_down = score_sector_policy("Manufacturing", [up, down], None, cyc, as_of_date="2026-12-20", role_filter="downstream_user")
    assert v_up.structural_theme == "SECULAR_TAILWIND"
    assert v_down.structural_theme == "STRUCTURAL_DRAG"


def test_capital_markets_reconciliation_moves_bse_out_of_contra_to_compounders(tmp_path):
    cyclical = SectorView("Capital Markets", 4, "HOLD", "HIGH", 6.0, axis_regime="TAILWIND", net_macro_score=32.5)
    thesis = HousePolicyThesis(
        sector="Capital Markets",
        structural_theme="SECULAR_TAILWIND",
        structural_score=70.0,
        thesis_name="Financialization",
        rationale="SIP + Demat compounding",
    )
    sebi_curb = PolicyClaim(
        "sebi1", "sebi26", "sebi", "2026-10-15", "Capital Markets", "fno", "domestic_platform",
        "regulatory_price_control", 2, "headwind", "Expiry curbs", "SEBI derivatives rationalization",
        time_horizon="cyclical_6_18m",
    )
    reconciled = score_sector_policy("Capital Markets", [sebi_curb], thesis, cyclical, as_of_date="2026-12-20")
    # Cyclical net score: 32.5 - 0.65*25 = 16.2 -> BALANCED; structural SECULAR_TAILWIND upgrades HOLD -> BUY with 4.5% cyclical cap
    assert reconciled.structural_theme == "SECULAR_TAILWIND"
    assert reconciled.axis_regime == "BALANCED"
    assert reconciled.rating == "BUY"
    assert reconciled.max_position_pct == 4.5
    assert len(reconciled.policy_citations) == 2

    views = {
        "Capital Markets": reconciled,
        "Media & Entertainment": SectorView("Media & Entertainment", 4, "HOLD", "MEDIUM", 2.25, axis_regime="BALANCED", net_macro_score=10.0),
    }
    comp_views = {
        "INE118H01025": CompanyView("INE118H01025", 4, 90.0, 2, 6.0),
        "INE191H01014": CompanyView("INE191H01014", 3, 74.0, 2, 2.25),
    }
    p = StrategyProfile()
    assert classify_growth_sleeve(GrowthHoldingIn("INE118H01025", "BSE LIMITED", "Capital Markets", 280_000, 232_000), views, comp_views, p) == ("compounders", "derived")
    # Neutral structural HOLD still stays contra_early
    assert classify_growth_sleeve(GrowthHoldingIn("INE191H01014", "PVR INOX", "Media & Entertainment", 280_000, 200_000), views, comp_views, p) == ("contra_early", "derived")


def test_financial_nbcf_markets_uses_roe_when_gnpa_absent_even_with_negative_lending_cfo():
    # Shriram-style NBFC where Yahoo records loan-book growth as -13,281 Cr CFO and provides no GNPA
    # pat_growth 4.92% -> E=1 -> anti-value-trap caps G=1; C=2 (ROE 14.75>=12), Q=2, R=2, Ro=2
    # learning_score = (25 + 40 + 30 + 30 + 15 + 20) / 3 = 160 / 3 = 53.3, Stage 2 (Repeating, NOT Stage 0 trap!)
    shriram = derive_company_payload_from_metrics({
        "isin": "INE721A01047",
        "name": "Shriram Finance Ltd.",
        "sector": "Banking & Finance",
        "archetype": "financial_nbcf_markets",
        "rev_growth_yoy_pct": 15.78,
        "pat_growth_yoy_pct": 4.92,
        "roe_pct": 14.75,
        "cfo_inr_cr": -13281.43,
        "pe_ratio": 14.53,
        "fwd_pe_ratio": 12.58,
    }, provenance="indexed")
    assert shriram["dimensions"]["cash_conversion"]["score"] == 2
    assert shriram["company_stage"] == 2
    assert shriram["learning_score"] == 53.3
    assert "value_trap_risk" not in shriram["broken_link_flags"]

    # Confirm YAML loaders parse data/ files cleanly
    theses = load_house_policy_theses(None)
    assert theses == {}
    claims = load_policy_claims(None)
    assert claims == []
