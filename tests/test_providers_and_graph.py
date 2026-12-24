import json
from types import SimpleNamespace

from indian_portfolio_agent.db.models import Base
from indian_portfolio_agent.graph import nodes as nodes_module
from indian_portfolio_agent.graph.state import create_initial_state
from indian_portfolio_agent.retrieve import providers
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool


def _mem_session():
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    Base.metadata.create_all(engine)
    return sessionmaker(engine, expire_on_commit=False)()


def test_non_blocking_web_first_graph_works_without_chromadb(monkeypatch):
    monkeypatch.setattr(nodes_module, "open_records_collection", lambda: (_ for _ in ()).throw(RuntimeError("no chroma")))
    monkeypatch.setattr(
        nodes_module,
        "research_sector_targeted",
        lambda sector, qs: SimpleNamespace(sector=sector, research_text="PIB 2026: ₹50,000 cr capex", citations=[]),
    )
    monkeypatch.setattr(
        nodes_module,
        "research_sector",
        lambda sector: SimpleNamespace(sector=sector, research_text="PIB 2026: ₹50,000 cr capex", citations=[]),
    )

    def fake_chat(messages, **kwargs):
        return json.dumps({
            "sector": "Defence",
            "policy_trajectory": "Expanding capex.",
            "tailwinds": ["Record budget"],
            "headwinds": ["Import reliance"],
            "rating": "BUY",
            "confidence": "HIGH",
            "time_horizon": "MEDIUM_TERM",
            "rationale": "Strong order conversion.",
            "key_risks": ["Delays"],
            "data_gaps": [],
            "evidence": {
                "policy": {"score": 3, "evidence": "DAP 2026"},
                "funding": {"score": 3, "evidence": "₹6.8L cr budget"},
                "conversion": {"score": 3, "evidence": "Exports +62%"},
                "earnings": {"score": 2, "evidence": "DPSU PAT +20%"},
            },
            "macro_axes": {
                "trade_tariff": {"score": 1, "evidence": "Indigenisation list"},
                "regulatory_pricing": {"score": 1, "evidence": "DAP reform"},
                "monetary_credit": {"score": 0, "evidence": ""},
                "fiscal_demand": {"score": 2, "evidence": "₹6.8L cr outlay"},
            },
        })

    monkeypatch.setattr(nodes_module, "openrouter_chat", fake_chat)

    s = create_initial_state(
        sector_universe=["Defence"],
        allow_web=True,
        global_macro_brief="GLOBAL MACRO BRIEF: IN-US 10Y 250 bps",
    )
    s.update(nodes_module.gap_analysis_node(s))
    assert "Defence" in s["gap_analysis"]

    s.update(nodes_module.web_research_node(s))
    assert "PIB 2026" in s["web_research"]["Defence"]["text"]

    s.update(nodes_module.sector_analysis_node(s))
    dive = s["sector_deep_dives"]["Defence"]
    assert dive["evidence_stage"] == 4
    assert dive["axis_regime"] == "TAILWIND"
    assert dive["provenance"] == "web"


def test_allow_web_false_skips_web_calls(monkeypatch):
    monkeypatch.setattr(nodes_module, "open_records_collection", lambda: (_ for _ in ()).throw(RuntimeError("no chroma")))
    s = create_initial_state(sector_universe=["Defence"], allow_web=False)
    wr = nodes_module.web_research_node(s)
    assert wr["web_research"]["Defence"]["mode"] == "disabled"
    sa = nodes_module.sector_analysis_node({**s, **wr})
    assert sa["sector_deep_dives"] == {}


def test_macro_provider_caches_and_indexed_overrides():
    with _mem_session() as session:
        calls = []

        def fake_macro_web(as_of):
            calls.append(as_of)
            return {
                "as_of_date": as_of,
                "us_10y_yield_pct": {"value": 4.2, "source_ref": "FRED web"},
                "in_10y_yield_pct": {"value": 6.8, "source_ref": "RBI web"},
                "china_ppi_yoy_pct": {"value": -2.0, "source_ref": "NBS web"},
            }

        snap1, res1, _ = providers.resolve_global_macro(session, as_of_date="2026-12-10", web_fn=fake_macro_web)
        session.commit()
        assert len(calls) == 1
        assert snap1.us_10y_yield_pct.provenance == "web"
        assert res1.china_supply_commodity == "DUMPING_HEADWIND"

        # Second call hits TTL cache (no new web call)
        _, _, _ = providers.resolve_global_macro(session, as_of_date="2026-12-10", web_fn=fake_macro_web)
        assert len(calls) == 1

        # Indexed MacroIndicator overrides cached web figure
        from indian_portfolio_agent.db.models import MacroIndicator
        session.add(MacroIndicator(
            series_id="us_10y_yield_pct", market="US", obs_date="2026-12-10",
            published_at="2026-12-10", value=4.6, unit="%", source="FRED_API",
        ))
        session.commit()
        snap3, res3, _ = providers.resolve_global_macro(session, as_of_date="2026-12-10", web_fn=fake_macro_web)
        assert snap3.us_10y_yield_pct.value == 4.6
        assert snap3.us_10y_yield_pct.provenance == "indexed"
        assert res3.rates_carry_regime == "TIGHT_NARROW_CARRY"  # 4.6 >= 4.5


def test_company_provider_uses_indexed_cache_and_concurrent_web():
    with _mem_session() as session:
        from indian_portfolio_agent.db.models import CompanyMetric
        session.add(CompanyMetric(
            isin="INE794A01010",
            name="NEULAND LABS",
            source="csv_import",
            as_of_date="2026-12-01",
            metrics_json=json.dumps({
                "isin": "INE794A01010", "name": "NEULAND LABS",
                "rev_growth_yoy_pct": 37.1, "ebitda_growth_yoy_pct": 76.0,
                "roce_pct": 22.5, "cfo_inr_cr": 420.0, "ebitda_inr_cr": 603.0,
                "fcf_inr_cr": 150.0, "wc_days": 110, "fwd_ev_ebitda": 24.0,
                "qualification_score": 3, "repeatability_score": 3,
                "macro_clusters": "us_export|china_supply",
            }),
        ))
        session.commit()

        web_calls = []

        def fake_co_web(isin, name, sector, brief):
            web_calls.append(isin)
            return {
                "isin": isin, "name": name, "sector": sector,
                "dimensions": {
                    "execution_growth": {"score": 1, "evidence": "FY26 -12% YoY"},
                    "cash_conversion": {"score": 1, "evidence": "155 debtor days"},
                    "qualification": {"score": 2, "evidence": "USFDA approved"},
                    "repeatability": {"score": 2, "evidence": "Repeat API"},
                    "garp_valuation": {"score": 2, "evidence": "30x LTM"},
                    "roce_discipline": {"score": 2, "evidence": "18% ROCE"},
                },
                "macro_exposure": {"macro_clusters": ["china_supply"]},
            }

        res = providers.resolve_company_scorecards(
            session,
            [
                ("INE794A01010", "NEULAND LABS", "Pharmaceuticals"),
                ("INE338H01029", "CONCORD BIOTECH", "Pharmaceuticals"),
            ],
            allow_web=True,
            web_fn=fake_co_web,
        )
        session.commit()
        assert web_calls == ["INE338H01029"]  # Neuland came from indexed CompanyMetric
        assert res["INE794A01010"]["provenance"] == "indexed"
        assert res["INE794A01010"]["company_stage"] == 4
        assert res["INE338H01029"]["provenance"] == "web"
        assert "value_trap_risk" in res["INE338H01029"]["broken_link_flags"]

        # Second call uses ResearchCache without re-calling web
        res2 = providers.resolve_company_scorecards(
            session,
            [("INE338H01029", "CONCORD BIOTECH", "Pharmaceuticals")],
            allow_web=True,
            web_fn=fake_co_web,
        )
        assert web_calls == ["INE338H01029"]
        assert res2["INE338H01029"]["company_stage"] == 2
