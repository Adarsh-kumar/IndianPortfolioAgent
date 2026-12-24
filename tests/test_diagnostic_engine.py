from __future__ import annotations

import time

import pytest
from fastapi.testclient import TestClient

from indian_portfolio_agent.analysis.company_scorecard import apply_company_scorecard
from indian_portfolio_agent.analysis.diagnostic_health import assess_portfolio_health
from indian_portfolio_agent.analysis.macro_regime import (
    GlobalMacroSnapshot,
    IndicatorPoint,
    assess_macro_regime,
)
from indian_portfolio_agent.api import app as app_module
from indian_portfolio_agent.portfolio.allocation import StrategyProfile
from indian_portfolio_agent.portfolio.growth_alignment import (
    CompanyView,
    GrowthHoldingIn,
    evaluate_growth_portfolio,
)
from indian_portfolio_agent.portfolio.sleeves import SectorView
from indian_portfolio_agent.portfolio.snapshot_store import (
    DiagnosticSnapshotBundle,
    SnapshotStore,
    load_bundle_from_file,
    scorecards_to_company_views,
    write_bundle_to_file,
)


def _sample_scorecard(
    isin: str,
    name: str,
    sector: str,
    *,
    e: int = 3,
    c: int = 3,
    q: int = 3,
    r: int = 3,
    g: int = 2,
    ro: int = 3,
    clusters: list[str] | None = None,
) -> dict:
    return apply_company_scorecard(
        {
            "isin": isin,
            "name": name,
            "sector": sector,
            "dimensions": {
                "execution_growth": {"score": e, "evidence": "Cited growth"},
                "cash_conversion": {"score": c, "evidence": "Cited CFO"},
                "qualification": {"score": q, "evidence": "Cited qualification"},
                "repeatability": {"score": r, "evidence": "Cited repeat orders"},
                "garp_valuation": {"score": g, "evidence": "Cited valuation"},
                "roce_discipline": {"score": ro, "evidence": "Cited ROCE"},
            },
            "macro_exposure": {"macro_clusters": clusters or ["us_export"]},
        },
        provenance="indexed",
    )


def _make_bundle() -> DiagnosticSnapshotBundle:
    snap = GlobalMacroSnapshot(
        as_of_date="2026-12-20",
        us_10y_yield_pct=IndicatorPoint(4.2, "2026-12-19", "indexed", "FRED"),
        in_10y_yield_pct=IndicatorPoint(6.7, "2026-12-19", "indexed", "RBI"),
        china_ppi_yoy_pct=IndicatorPoint(-2.2, "2026-12-10", "indexed", "NBS"),
    )
    assess = assess_macro_regime(snap)
    sectors = {
        "Pharmaceuticals": SectorView(
            "Pharmaceuticals", 4, "BUY", "HIGH", 6.0, axis_regime="TAILWIND", net_macro_score=20.0
        ),
        "Manufacturing": SectorView(
            "Manufacturing", 3, "BUY", "MEDIUM", 4.0, axis_regime="BALANCED", net_macro_score=5.0
        ),
        "Capital Markets": SectorView(
            "Capital Markets", 3, "BUY", "HIGH", 6.0, axis_regime="TAILWIND", net_macro_score=15.0
        ),
        "Energy & Power": SectorView(
            "Energy & Power", 2, "HOLD", "MEDIUM", 2.0, axis_regime="BALANCED", net_macro_score=0.0
        ),
    }
    cards = {
        # Stage 4 GARP Compounder
        "INE794A01010": _sample_scorecard(
            "INE794A01010", "NEULAND LABS", "Pharmaceuticals",
            e=3, c=3, q=3, r=3, g=2, ro=3, clusters=["us_export"],
        ),
        # Stage 1 value_trap_risk
        "INE987B01026": _sample_scorecard(
            "INE987B01026", "NATCO PHARMA", "Pharmaceuticals",
            e=1, c=1, q=3, r=1, g=2, ro=1, clusters=["china_supply"],
        ),
        # Stage 2 qual_without_cash
        "INE045J01034": _sample_scorecard(
            "INE045J01034", "FINEOTEX CHEM", "Manufacturing",
            e=3, c=1, q=2, r=2, g=2, ro=3, clusters=["china_supply"],
        ),
    }
    master = {
        "INE794A01010": {"canonical_sector": "Pharmaceuticals", "archetype": "complex_mfg_pharma"},
        "INE987B01026": {"canonical_sector": "Pharmaceuticals", "archetype": "complex_mfg_pharma"},
        "INE045J01034": {"canonical_sector": "Manufacturing", "archetype": "complex_mfg_pharma"},
    }
    return DiagnosticSnapshotBundle(
        snapshot_version="2026-12-20T06:00:00Z",
        ruleset_version="0.1.0",
        macro_snapshot=snap,
        macro_assessment=assess,
        security_master=master,
        sector_views=sectors,
        company_scorecards=cards,
        company_views=scorecards_to_company_views(cards),
    )


def test_assess_portfolio_health_deterministic_arithmetic():
    bundle = _make_bundle()
    prof = StrategyProfile(risk_band="medium")
    holdings = [
        # 500k in NIFTYBEES (core: 50%), 250k in NEULAND (compounders: 25%, Stage 4),
        # 150k in FINEOTEX (policy_cyclical: 15%, Stage 2 qual_without_cash),
        # 100k in GOLDBEES (ballast: 10%)
        # Note: Fineotex cap is 2.5% -> 150k (15%) exceeds 25k cap by 125k (12.5% of 1M)!
        # Active direct equity = 250k + 150k = 400k -> Pharma 250/400=62.5% (+37.5 above 25% -> sector_pen capped at 30),
        # china_supply cluster = 150/400=37.5% (+7.5 above 30% -> 7.5*0.6 = 4.5 cluster_pen).
        GrowthHoldingIn("INF204KB14I2", "NIFTYBEES ETF", "Unmapped", 500_000.0, 400_000.0),
        GrowthHoldingIn("INE794A01010", "NEULAND LABS", "Pharmaceuticals", 250_000.0, 200_000.0),
        GrowthHoldingIn("INE045J01034", "FINEOTEX CHEM", "Manufacturing", 150_000.0, 120_000.0),
        GrowthHoldingIn("INF204KB17I5", "NIPPON GOLD ETF", "Unmapped", 100_000.0, 90_000.0),
    ]
    alignment = evaluate_growth_portfolio(
        holdings, bundle.sector_views, bundle.company_views, profile=prof
    )
    out = assess_portfolio_health(
        alignment, holdings, bundle.company_views, bundle.sector_views, profile=prof
    )
    subs = {s.dimension: s.score for s in out.sub_scores}

    # stage_quality: (250k*100 + 150k*50) / 400k = 32,500k / 400k = 81.25 -> 81.2 (or 81.3 round half to even: 81.2)
    assert subs["stage_quality"] == pytest.approx(81.25, abs=0.1)
    # cash_integrity: 100 - 45 * (150k / 400k) = 100 - 16.875 = 83.125 -> 83.1
    assert subs["cash_integrity"] == pytest.approx(83.1, abs=0.1)
    # macro_diversification:
    # - us_export cluster = 250/400 = 62.5% -> (62.5 - 30)*0.6 = 19.5
    # - china_supply cluster = 150/400 = 37.5% -> (37.5 - 30)*0.6 = 4.5
    # - total cluster_penalty = 24.0; sector_penalty = (37.5 + 12.5) capped at 30.0
    # -> 100 - 24.0 - 30.0 = 46.0
    assert subs["macro_diversification"] == pytest.approx(46.0, abs=0.1)
    # sleeve_balance: drifts = |50-45|+|25-25|+|15-15|+|0-5|+|10-10| = 10; 100 - 10/2 - 0 = 95.0
    assert subs["sleeve_balance"] == 95.0
    # sizing_discipline: over_cap excess = (250k-60k) + (150k-25k) = 190k+125k = 315k = 31.5% -> 100 - 31.5*2.5 = 21.25 -> 21.2
    assert subs["sizing_discipline"] == pytest.approx(21.2, abs=0.2)
    # composite: 0.30*81.2 + 0.25*83.1 + 0.20*46.0 + 0.15*95.0 + 0.10*21.2 = 24.36 + 20.775 + 9.20 + 14.25 + 2.12 = 70.7
    assert out.composite_score == pytest.approx(70.7, abs=0.2)
    assert out.scored_coverage_pct == 100.0
    assert out.unscored_tail_count == 0


def test_snapshot_store_json_roundtrip_and_admin_kill_switch(tmp_path):
    bundle = _make_bundle()
    path = tmp_path / "snapshots" / "latest.json"
    write_bundle_to_file(bundle, path)
    loaded = load_bundle_from_file(path)

    assert loaded.snapshot_version == bundle.snapshot_version
    assert set(loaded.company_views) == {"INE794A01010", "INE987B01026", "INE045J01034"}

    store = SnapshotStore(loaded)
    q_bundle = store.quarantine("ine987b01026")
    assert "INE987B01026" not in q_bundle.company_views
    assert q_bundle.quarantined_isins == frozenset({"INE987B01026"})

    restored = store.unquarantine("INE987B01026")
    assert "INE987B01026" in restored.company_views
    assert restored.quarantined_isins == frozenset()


def test_stateless_diagnose_endpoint_handles_tail_duplicates_quarantine_and_latency(tmp_path):
    bundle = _make_bundle()
    store = SnapshotStore(bundle)
    app_module.app.dependency_overrides[app_module.get_snapshot_store] = lambda: store
    try:
        client = TestClient(app_module.app)

        st = client.get("/v1/snapshot/status")
        assert st.status_code == 200
        assert st.json()["companies_count"] == 3

        # Quarantine Natco via admin kill-switch
        store.quarantine("INE987B01026")

        payload = {
            "risk_band": "balanced",
            "min_analysis_inr": 50000,
            "holdings": [
                # Duplicate ISIN lots (e.g. CDSL two folios): 100k + 150k = 250k Neuland
                {"isin": "INE794A01010", "name": "NEULAND LABS", "quantity": 10, "buy_value": 100000, "current_value": 100000},
                {"isin": "INE794A01010", "name": "NEULAND LABS", "quantity": 15, "buy_value": 100000, "current_value": 150000},
                # Quarantined ISIN
                {"isin": "INE987B01026", "name": "NATCO PHARMA", "quantity": 100, "buy_value": 120000, "current_value": 100000},
                # Unscored micro-cap outside pre-computed universe
                {"isin": "INE999Z01099", "name": "MICROCAP TAIL", "quantity": 500, "buy_value": 100000, "current_value": 150000},
                # Tracking (<50k)
                {"isin": "INE814H01029", "name": "TRACKING TINY", "quantity": 1, "buy_value": 1000, "current_value": 1200},
            ],
        }
        r = client.post("/v1/diagnose", json=payload)
        assert r.status_code == 200
        body = r.json()

        meta = body["metadata"]
        assert meta["snapshot_version"] == "2026-12-20T06:00:00Z"
        assert meta["unscored_tail_count"] == 1
        assert meta["unscored_tail_value"] == 150000.0
        assert meta["quarantined_count"] == 1
        # Covered non-tracking value = Neuland (250k) / (250k + 100k + 150k = 500k) = 50.0%
        assert meta["scored_coverage_pct"] == 50.0
        assert "not personalized investment advice" in meta["sebi_disclosure"].lower()

        by_isin = {h["isin"]: h for h in body["holdings"]}
        assert by_isin["INE794A01010"]["current_value"] == 250000.0
        assert by_isin["INE794A01010"]["status"] == "scored"
        assert by_isin["INE987B01026"]["status"] == "quarantined"
        assert by_isin["INE999Z01099"]["status"] == "unscored_tail"
        assert by_isin["INE814H01029"]["status"] == "tracking"

        # 50-stock latency SLA benchmark (<200ms)
        fifty_holdings = [
            {
                "isin": f"INE000A{i:05d}",
                "name": f"STOCK {i}",
                "quantity": 100,
                "buy_value": 100000.0,
                "current_value": 110000.0,
            }
            for i in range(47)
        ] + [
            {"isin": "INE794A01010", "name": "NEULAND", "quantity": 100, "buy_value": 200000, "current_value": 250000},
            {"isin": "INE045J01034", "name": "FINEOTEX", "quantity": 500, "buy_value": 120000, "current_value": 150000},
            {"isin": "INF204KB14I2", "name": "NIFTYBEES ETF", "quantity": 1000, "buy_value": 300000, "current_value": 400000},
        ]
        t0 = time.perf_counter()
        bench = client.post("/v1/diagnose", json={"risk_band": "aggressive", "holdings": fifty_holdings})
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert bench.status_code == 200
        assert bench.json()["metadata"]["latency_ms"] < 200.0
        assert elapsed_ms < 200.0
    finally:
        app_module.app.dependency_overrides.clear()
