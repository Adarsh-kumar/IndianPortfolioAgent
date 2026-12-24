from __future__ import annotations

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from indian_portfolio_agent.analysis.macro_regime import GlobalMacroSnapshot, assess_macro_regime
from indian_portfolio_agent.analysis.policy_claims import HousePolicyThesis, score_sector_policy
from indian_portfolio_agent.analysis.sector_quant_pulse import compile_sector_quant_pulses
from indian_portfolio_agent.analysis.sub_sector_execution import derive_sub_sector_execution_views
from indian_portfolio_agent.db.models import Base
from indian_portfolio_agent.portfolio.sleeves import SectorView
from indian_portfolio_agent.portfolio.snapshot_store import build_bundle_from_local_state

_QUANT_SAMPLE = {
    "fpi_as_of": "2026-12-15",
    "iip_as_of": "2026-10-31",
    "rbi_credit_as_of": "2026-10-31",
    "fpi_sectors": {
        "Chemicals": {
            "canonical_sectors": ["Manufacturing"],
            "sub_sectors": ["specialty_chemicals"],
            "auc_inr_cr": 100000.0,
            "net_90d_inr_cr": -5000.0,  # -5% AUC -> -100 FPI score
        },
        "Power": {
            "canonical_sectors": ["Energy & Power"],
            "sub_sectors": ["power_generation_renewables", "power_transmission"],
            "auc_inr_cr": 200000.0,
            "net_90d_inr_cr": 8000.0,   # +4% AUC -> +80 FPI score
        },
    },
    "iip_sectors": {
        "Manufacture of Chemicals and Chemical Products": {
            "canonical_sectors": ["Manufacturing"],
            "sub_sectors": ["specialty_chemicals"],
            "latest_yoy_pct": -1.5,
            "momentum_delta_pp": -2.0,
        },
        "Electricity & Gas Supply": {
            "canonical_sectors": ["Energy & Power"],
            "sub_sectors": ["power_generation_renewables", "power_transmission"],
            "latest_yoy_pct": 21.0,
            "momentum_delta_pp": 2.4,
        },
    },
    "rbi_credit_sectors": {
        "Power": {
            "canonical_sectors": ["Energy & Power"],
            "sub_sectors": ["power_generation_renewables", "power_transmission"],
            "yoy_pct": 22.9,
        },
    },
}


def test_compile_sector_quant_pulses_and_divergence_guard():
    sec_pulses, sub_pulses = compile_sector_quant_pulses(_QUANT_SAMPLE)

    chem_sub = sub_pulses["specialty_chemicals"]
    assert chem_sub.pulse_label == "DIVERGING"
    assert chem_sub.execution_pulse_score <= -15.0
    assert "[IndiaQuant]" in chem_sub.citation

    pwr = sec_pulses["Energy & Power"]
    assert pwr.pulse_label == "CONFIRMED"
    assert pwr.execution_pulse_score >= 20.0

    # Divergence guard downgrades BUY -> HOLD even with a secular House Thesis
    thesis = HousePolicyThesis(
        sector="Manufacturing",
        structural_theme="SECULAR_TAILWIND",
        structural_score=35.0,
        thesis_name="China+1 Mfg",
        rationale="",
    )
    base_view = SectorView(
        sector="Manufacturing",
        stage=4,
        rating="BUY",
        confidence="MEDIUM",
        max_position_pct=4.5,
        net_macro_score=10.0,
        axis_regime="BALANCED",
    )
    guarded = score_sector_policy(
        "Manufacturing",
        [],
        thesis,
        base_view,
        as_of_date="2026-12-21",
        quant_pulse=sec_pulses["Manufacturing"],
    )
    assert guarded.rating == "HOLD"
    assert guarded.max_position_pct == 3.5
    assert any("[IndiaQuant]" in c for c in guarded.policy_citations)


def test_sub_sector_and_snapshot_store_wire_quant_pulses(tmp_path):
    from indian_portfolio_agent.retrieve.india_quant_sync import save_india_sector_quant

    save_india_sector_quant(_QUANT_SAMPLE, tmp_path / "india_sector_quant.yaml")
    (tmp_path / "security_master.csv").write_text(
        "isin,symbol,name,canonical_sector,sub_sector,value_chain_role,archetype\n"
        "INE045J01034,FCL,FINEOTEX CHEM,Manufacturing,specialty_chemicals,upstream_producer,complex_mfg_pharma\n",
        encoding="utf-8",
    )

    macro_snap = GlobalMacroSnapshot(as_of_date="2026-12-21")
    macro_assess = assess_macro_regime(macro_snap)
    _, sub_pulses = compile_sector_quant_pulses(_QUANT_SAMPLE)
    sub_views = derive_sub_sector_execution_views(
        macro_snap=macro_snap,
        macro_assess=macro_assess,
        claims=[],
        theses={},
        security_master={"INE045J01034": {"canonical_sector": "Manufacturing", "sub_sector": "specialty_chemicals"}},
        company_scorecards={},
        as_of_date="2026-12-21",
        quant_pulses=sub_pulses,
    )
    assert "[IndiaQuant]" in sub_views["specialty_chemicals"].verdict_note
    assert sub_views["specialty_chemicals"].top_down_score < 0.0

    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    Base.metadata.create_all(engine)
    with sessionmaker(engine, expire_on_commit=False)() as s:
        bundle = build_bundle_from_local_state(
            s,
            data_dir=tmp_path,
            outputs_dir=tmp_path / "out",
        )
    assert any("[IndiaQuant]" in c for c in bundle.sector_views["Energy & Power"].policy_citations)
    assert "[IndiaQuant]" in bundle.sub_sector_execution["specialty_chemicals"].verdict_note
