# Product Requirements Document: B2B Macro-Based Portfolio Diagnostic & Client Acquisition Engine

**Version:** `v0.3` (Phase 0 & Phase 1 Complete · Dual-Horizon Policy & Tunable Verification Engine)  
**Date:** 2026-12-21  
**Related Personal Baseline:** [docs/pms_prd.md](pms_prd.md)

---

## 1. Locked Product Decisions (Scope Baseline)

| Dimension | Locked v1 Choice | Rationale |
| --- | --- | --- |
| **Primary User & Commercial Buyer** | **Broker RMs / Franchisees & Independent RIAs** (legacy full-service franchisees, regional wealth desks, MFDs/RIAs) | Uses 1-click audit of a prospect’s existing competitor/CDSL holdings as a **client acquisition & AUM consolidation wedge** without waiting 12–18 months for Tier-1 B2C app procurement. |
| **SEBI Compliance Boundary** | **Pure Diagnostics & Macro Risk Radar** | Outputs Portfolio Health Score, US/China/India macro sensitivity, factor crowding, working-capital/value-trap flags, and position-cap alerts—**zero direct "Buy X / Sell Y" stock tips**, avoiding personalized IA/RA advisory triggers on the vendor SDK. |
| **Delivery Form Factor** | **SaaS RM Audit Portal + Stateless Scoring API** | RMs upload CDSL CAS / multi-broker CSVs and export a white-labeled Client Diagnostic Report; the underlying diagnostic engine runs statelessly in `<200ms` so it packages cleanly into a VPC-deployable Docker SDK for mid-tier/Tier-1 brokers later. |
| **Equity Coverage & Freshness SLA** | **NSE Top 500** pre-computed quarterly + **Daily US/China/India Macro Regime** | Covers >90% of typical retail delivery AUM cleanly with audited numbers; zero live LLM calls in the user-facing request path. |

---

## 2. Problem Statement & Acquisition Hook

### The Retail & Broker Reality
Retail equity investors frequently accumulate **30–50 fragmented stocks** across bull cycles with hidden macro crowding (e.g., 60%+ exposed to Chinese pricing pressure or rate sensitivity), oversized drawdown positions, and zero distinction between compounders vs. capital-traps. Legacy brokers and their RM/franchisee networks struggle to win these idle accounts away from discount platforms because their current onboarding pitch offers only generic market commentary or backward-looking P&L charts.

### The Core Wedge ("X-Ray Before You Pitch")
An RM meets a prospect holding a **₹40L–₹2Cr portfolio** at Groww/Zerodha/another broker:
1. Prospect shares a **CDSL CAS PDF/XML** or broker Excel/CSV holding export.
2. Within **5 seconds** (`<200ms` scoring engine + PDF/HTML render), the RM hands the prospect a branded, citation-backed **Global Macro & Fragility X-Ray**:
   - *"66% of your portfolio sits exposed to China oversupply / dumping risk."*
   - *"29% of your capital is locked in high-drawdown contra/unproven bets vs. a 5% prudent ceiling."*
   - *"3 holdings (₹6.1L) are flagged `value_trap_risk` or `qual_without_cash` with collapsing ROCE / negative CFO."*
   - *"Zero ETF core / ballast anchoring the book."*
3. The RM uses the diagnostic—**without needing an external LLM black box or risky stock tips**—to start an objective portfolio-cleanup & consolidation conversation mapped to the broker's own SEBI-compliant wealth/RA offerings.

---

## 3. Hard Non-Goals & Compliance Invariants (v1)

To ship cleanly and stay deployable across SEBI-regulated intermediaries:

1. **No Stock Buy/Sell Recommendations in v1:** The engine never emits *"Buy Syngene"* or *"Sell Natco"*. It emits deterministic diagnostic verdicts (`value_trap_risk`, `qual_without_cash`, `priced_for_perfection`, `over_cap_breach`, `sector_macro_headwind`, `cluster_concentration`). *(Mapping trims to a partner broker's own RA buy-list is deferred to v2 behind an explicit RA adapter.)*
2. **No Live LLM Calls or Web Search on the Diagnostic Request Path:** Every client diagnostic request (`POST /v1/diagnose`) runs **100% deterministic Python math** against pre-computed, audited stores. Zero hallucination risk, reproducible outputs, `<200ms` p95 latency.
3. **No Black-Box Scores:** Every company score (`0–100`), stage (`0–4`), and macro alert must carry exact underlying numeric values, `as_of` dates, source citations, and `provenance` (`indexed` vs `curated`).
4. **No Client PII Persistence in Stateless API Mode:** When called via API/SDK, the diagnostic engine processes in-memory holding payloads (`[{isin, qty, avg_buy_price, market_price}]`) and returns JSON without writing prospect names/PAN/holdings to disk. *(Only the RM SaaS Portal optionally saves anonymized/workspace audit sessions when explicitly enabled by the advisor.)*
5. **No Silent Guessing on Micro-Cap Tail Holdings:** Holdings outside the pre-computed NSE Top 500 universe are never scored with fabricated defaults or on-the-fly LLM guesses inside `<200ms`; they are explicitly classified into `unscored_tail` (above `min_analysis_inr`) or `tracking` (below threshold) with full coverage transparency.

---

## 4. Target System Architecture (Three Decoupled Planes)

Reuses and hardens the pure decision core already built in `IndianPortfolioAgent`:

```text
┌─────────────────────────────────────────────────────────────────────────┐
│ PLANE A: Offline Intelligence Factory (Scheduled Jobs + Analyst Desk)   │
│  • Macro Updater (FRED + India/China series -> macro_regime & matrix)   │
│  • Dual-Horizon Policy Compiler (house_policy_thesis + sync_policy_claims│
│    over PIB RSS, RBI & SEBI circulars -> cited policy_claims.yaml)      │
│  • Sub-Sector Registry (NSE-500 security_master: sector, sub_sector,    │
│    archetype, value_chain_role) + Tunable analyst_query_config.yaml     │
│  • 4-Node LangGraph Verification (company_workflow.py) + Human QA Gate  │
└───────────────────────────────┬─────────────────────────────────────────┘
                                │ Publishes immutable versioned snapshot
                                ▼ (`data/snapshots/latest.json` + archive)
┌─────────────────────────────────────────────────────────────────────────┐
│ PLANE B: Stateless Runtime Diagnostic Engine (<200ms pure Python API)   │
│  • Joins [Uploaded Holdings] × [Snapshot: Macro + Policy + NSE-500]     │
│  • Runs growth_alignment.py (Sleeves, Caps, Clusters, Fragility Flags)  │
│  • Computes Composite Portfolio Health Score + Explainability Payload    │
└───────────────────────────────┬─────────────────────────────────────────┘
                                │ Stateless Diagnostic JSON
                                ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ PLANE C: SaaS RM & Analyst Portal + White-Label Report Renderer         │
│  • Multi-format Ingestion (CDSL CAS, Groww, Zerodha, Angel, CSV/XLSX)   │
│  • Analyst Query & Policy Workbench (tune sector/stock lenses & sync)   │
│  • Partner Branding Config + Interactive X-Ray + Print-Ready Audit PDF  │
└─────────────────────────────────────────────────────────────────────────┘
```

### Existing Modules Directly Reused
- **Macro & Matrix:** [macro_regime.py](file:///Users/adarshkumar/workspace/github.com/IndianPortfolioAgent/src/indian_portfolio_agent/analysis/macro_regime.py), [sector_matrix.py](file:///Users/adarshkumar/workspace/github.com/IndianPortfolioAgent/src/indian_portfolio_agent/analysis/sector_matrix.py), [macro_sync.py](file:///Users/adarshkumar/workspace/github.com/IndianPortfolioAgent/src/indian_portfolio_agent/retrieve/macro_sync.py)
- **Dual-Horizon Policy & Sync:** [policy_claims.py](file:///Users/adarshkumar/workspace/github.com/IndianPortfolioAgent/src/indian_portfolio_agent/analysis/policy_claims.py), [policy_releases.py](file:///Users/adarshkumar/workspace/github.com/IndianPortfolioAgent/src/indian_portfolio_agent/acquire/sources/policy_releases.py), [policy_compiler.py](file:///Users/adarshkumar/workspace/github.com/IndianPortfolioAgent/src/indian_portfolio_agent/retrieve/policy_compiler.py), [sync_policy_claims.py](file:///Users/adarshkumar/workspace/github.com/IndianPortfolioAgent/src/indian_portfolio_agent/cli/sync_policy_claims.py)
- **Tunable Niche Verification Graph:** [policy_context.py](file:///Users/adarshkumar/workspace/github.com/IndianPortfolioAgent/src/indian_portfolio_agent/analysis/policy_context.py), [company_workflow.py](file:///Users/adarshkumar/workspace/github.com/IndianPortfolioAgent/src/indian_portfolio_agent/graph/company_workflow.py), [analyst_query_config.yaml](file:///Users/adarshkumar/workspace/github.com/IndianPortfolioAgent/data/analyst_query_config.yaml)
- **Company Scorecard & Grounding:** [company_scorecard.py](file:///Users/adarshkumar/workspace/github.com/IndianPortfolioAgent/src/indian_portfolio_agent/analysis/company_scorecard.py), [grounding.py](file:///Users/adarshkumar/workspace/github.com/IndianPortfolioAgent/src/indian_portfolio_agent/portfolio/grounding.py)
- **Registry, Snapshot & Stateless Engine:** [security_master_builder.py](file:///Users/adarshkumar/workspace/github.com/IndianPortfolioAgent/src/indian_portfolio_agent/portfolio/security_master_builder.py), [snapshot_store.py](file:///Users/adarshkumar/workspace/github.com/IndianPortfolioAgent/src/indian_portfolio_agent/portfolio/snapshot_store.py), [snapshot_publisher.py](file:///Users/adarshkumar/workspace/github.com/IndianPortfolioAgent/src/indian_portfolio_agent/portfolio/snapshot_publisher.py), [diagnostic_service.py](file:///Users/adarshkumar/workspace/github.com/IndianPortfolioAgent/src/indian_portfolio_agent/portfolio/diagnostic_service.py), [growth_alignment.py](file:///Users/adarshkumar/workspace/github.com/IndianPortfolioAgent/src/indian_portfolio_agent/portfolio/growth_alignment.py)

---

## 5. Functional Requirements (v1 Scope)

### FR-1: Multi-Broker & CDSL CAS Portfolio Ingestion
- **Supported Formats (v1):**
  1. **CDSL CAS** (Consolidated Account Statement — equity ISINs, quantity, current valuation; handles missing buy price gracefully when only market value exists).
  2. **Broker Exports:** Groww `.xlsx`, Zerodha Console `.xlsx`/`.csv`, Angel One / generic CSV (`isin, name, qty, buy_value, current_value`).
- **ETF & Tracking Filter:**
  - Identify mutual-fund/index ETFs via `INF*` ISIN prefix and name patterns.
  - Bucket positions where `max(buy_value, current_value) < min_analysis_inr` (configurable, default `₹50,000`) as **`tracking`**, excluded from sprawl/risk penalties.

### FR-2: Daily Tri-Polar Global Macro Engine (India + US + China)
- Track the **17 structured indicators** in `GlobalMacroSnapshot` across **4 deterministic regimes**:
  1. **Rates & Carry (`IN` + `US`):** US 10Y yield, India 10Y G-Sec yield, Fed Funds, RBI Repo, India CPI YoY, IN–US 10Y spread (bps).
  2. **Liquidity, FX & Flows (`US` + `IN`):** DXY index, USD/INR, USD/INR YoY %, US HY OAS (bps), 90d Net FPI Equity flows.
  3. **Domestic Growth & Credit (`IN`):** Bank credit growth YoY %, India Mfg PMI, Union Capex YTD YoY %.
  4. **China Supply & Commodity (`CHINA` + `GLOBAL`):** Brent crude USD, China PPI YoY %, USD/CNY, US ISM Mfg PMI.
- **Sector Macro Transmission Table:** Deterministic mapping of how active macro regimes affect each canonical sector across **4 axes** (`trade_tariff`, `regulatory_pricing`, `monetary_credit`, `fiscal_demand`) and **6 macro factor clusters** (`china_supply`, `us_export`, `govt_capex`, `rate_credit`, `domestic_consumption`, `regulatory_sensitive`), each flagged if portfolio active exposure exceeds `30%`.

### FR-3: Pre-Computed NSE Top 500 Grounding Store & Dual-Horizon Policy Engine
- **Granular Security Master (`security_master.csv`):** Covers NSE Top 500 + curated holdings with `isin, symbol, name, canonical_sector, archetype, nse_industry, sub_sector, value_chain_role` (`upstream_producer`, `downstream_user`, `exporter`, `domestic_platform`, `all`).
- **Dual-Horizon Policy Reconciliation:**
  - **Horizon 1 — Structural Alignment (`3–10y`):** Curated `data/house_policy_thesis.yaml` capturing developing-economy S-curves and multi-year reforms (`SECULAR_TAILWIND`, `NEUTRAL`, `STRUCTURAL_DRAG`).
  - **Horizon 2 — Execution Policy Claims:** Short, dated PIB/RBI/SEBI/DGTR releases compiled offline via `sync_policy_claims` into citation-verified `PolicyClaim` records (`data/policy_claims.yaml`), weighted deterministically by `commitment_stage` (`1–4`), time decay, automatic slot supersession, and `value_chain_role`.
  - **Reconciliation Rule:** Secular developing-economy compounders (e.g. `Capital Markets`) stay protected from being misclassified into `contra_early` by short-term regulatory friction (e.g. SEBI F&O expiry curbs), which instead tightens cyclical caps.
- **Quarterly Financial Store & Sub-Sector Verification:** Pre-populate `company_metrics` for Top 500 (`rev_growth_yoy_pct`, `ebitda_growth_yoy_pct`, `pat_growth_yoy_pct`, `roce_pct`, `roe_pct`, `cfo_inr_cr`, `ebitda_inr_cr`, `fcf_inr_cr`, `wc_days`, `gnpa_pct`, `ltm_ev_ebitda`, `fwd_ev_ebitda`, `pe_ratio`, `fwd_pe_ratio`, `order_book_to_bill`, `macro_clusters`). Offline `qualification` / `repeatability` and `policy_promise_checks` run through the **4-node LangGraph `company_workflow.py`** (`bind_policy_context -> company_gap_analysis -> targeted_company_research -> score_and_merge`), never firing generic sector templates when sub-sector & claim context exists.
- **Coverage Transparency Rule:** Holdings outside the scored universe (excluding `INF*` ETFs and `< min_analysis_inr` tracking) classify into **`unscored_tail`** with explicit coverage telemetry (`scored_coverage_pct`).

### FR-4: Portfolio Health & Fragility Diagnostics (`<200ms`)
Compute deterministically for any uploaded portfolio:
1. **Portfolio Health Score (`0–100`) & Sub-Scores:** Weighted diagnostic across Quality/Stage Mix, Cash Conversion Integrity, Macro Diversification, Position Sizing Discipline, and Core/Ballast Balance *(formula to be finalized in v0.2 iteration)*.
2. **Growth-Alignment Sleeve Breakdown:** Actual % vs. target band (`core`, `compounders`, `policy_cyclical`, `contra_early`, `ballast`, `tracking`, `unscored_tail`) conditioned on investor risk band (`conservative` / `medium` / `aggressive`).
3. **Top Risk & Fragility Alerts (Explainable, Citation-Backed):**
   - **Macro Cluster Crowding:** e.g., `65.9%` in `china_supply` (>30% ceiling).
   - **Position Cap Breaches:** Active holdings exceeding their stage/valuation-adjusted cap (`6.0%` max for `Stage 4`, scaled down by `0.67x` when `garp_valuation == 0` / `priced_for_perfection`, or `2.0%` max in `contra_early`).
   - **Broken-Link Watchlist Flags:** Holding-level alerts explaining *why* (`value_trap_risk`: stagnant growth + weak cash/ROCE; `qual_without_cash`: strong P&L/moat with negative CFO or bloated working capital; `priced_for_perfection`: valuation leaves zero margin for execution error).
   - **Sprawl & Tail Clutter:** Active direct count vs. target ceiling (e.g., `42 vs 20–30`), flagging sub-`1.5%` tail positions.

### FR-5: RM Audit Portal & White-Label Client Deliverable
- **RM Portal Workflow:**
  1. RM logs into tenant workspace (`OrgBranding`: broker/RIA name, logo, accent color, SEBI registration disclaimer footer).
  2. Uploads prospect CAS / CSV and selects prospect risk band (`Conservative` / `Balanced` / `Aggressive`).
  3. Views interactive **1-Screen X-Ray** (`Macro Cockpit` + `Health Score` + `Fragility Radar` + `Holding-by-Holding Evidence Drawer` + `RM Talking Points` explaining *macro & risk gaps* without making unauthorized buy calls).
  4. Clicks **Export Branded Audit PDF** (or shareable read-only link) to send to the prospect.

### FR-6: Regulatory Governance & Audit Trail
- Every API/report output stamps:
  - `snapshot_version_id` (immutable reference to the macro + NSE-500 fundamentals batch used)
  - `scoring_ruleset_version` (SemVer of deterministic rules)
  - `coverage_pct` (share of portfolio deterministically scored)
  - `sebi_ai_disclosure_text` + configurable partner disclaimer
- **Admin Kill Switch:** Instant ability to quarantine/override any single `ISIN` scorecard or pause a sector rule across all tenant diagnostics if a corporate event (e.g., sudden USFDA alert, accounting restatement, demerger) invalidates stale quarterly numbers.

### FR-7: Analyst-Tunable Query Templates & Verification Lenses (`analyst_query_config.yaml`)
- Research teams (multi-analyst desk) can configure and version-control verification behavior in **`data/analyst_query_config.yaml`** without changing Python code:
  1. **Sector Tuning (`sectors`):** Override/add `extra_focus` bullet checkpoints and `query_templates` (supports `{sector}`, `{year}`) consumed by `gap_analysis_node`.
  2. **Sub-Sector Lenses (`sub_sectors`):** Customize `label`, `default_clusters`, `verification_focus`, `falsification_risks`, and `query_templates` (`{name}`, `{isin}`, `{sub_sector_label}`, `{claim_theme}`, `{year}`) consumed by `company_workflow.py`.
  3. **Company-Level Pins (`companies` keyed by ISIN/symbol):** Pin stock-specific `sub_sector` / `value_chain_role` overrides, `verification_focus`, and priority `custom_queries` that always supersede generic LLM query proposals in `company_gap_analysis`.
- **Phase 2 Analyst Workbench Extension:** Expose `analyst_query_config.yaml` read/edit + dry-run query preview inside the internal Admin/Analyst portal tab so research analysts can iterate on queries cleanly prior to snapshot rebuild.

---

## 6. Core Stateless API Contract (`POST /v1/diagnose`)

```json
// Request (zero PII: no name, PAN, phone, or account ID)
{
  "risk_band": "medium",
  "min_analysis_inr": 50000,
  "holdings": [
    {
      "isin": "INE769A01020",
      "name": "AARTI INDUSTRIES LTD",
      "quantity": 363,
      "buy_value": 177438.03,
      "current_value": 159048.45
    }
  ],
  "external_assets": {
    "ballast_inr": 0
  }
}
```

```json
// Response (<200ms p95)
{
  "metadata": {
    "snapshot_version": "2026-12-20T06:00:00Z",
    "ruleset_version": "0.1.0",
    "scored_coverage_pct": 94.2,
    "unscored_tail_count": 2,
    "latency_ms": 18
  },
  "macro_regime": {
    "rates_carry_regime": "...",
    "liquidity_flow_regime": "...",
    "domestic_growth_credit": "...",
    "china_supply_commodity": "...",
    "alerts": []
  },
  "portfolio_health": {
    "composite_score": 61.4,
    "sprawl_count": 42,
    "contra_ceiling_breached": true,
    "sleeves": [],
    "factor_clusters": [],
    "top_risks": []
  },
  "holdings": [
    {
      "isin": "INE769A01020",
      "status": "scored",
      "sector": "Manufacturing",
      "archetype": "complex_mfg_pharma",
      "sleeve": "compounders",
      "company_stage": 3,
      "learning_score": 66.7,
      "cap_pct": 3.4,
      "weight_pct": 1.82,
      "flags": [],
      "evidence_summary": {}
    }
  ]
}
```

---

## 7. Delivered Phase-1 Architecture ("Plane A" Offline Intelligence Factory)

Implemented across Phase 1 (Increments 1A–1C) and Dual-Horizon Policy Steps 1–2:

1. **NSE-500 & Granular Registry (`security_master_builder.py`):**
   - Ingests official Nifty 500 constituent CSV (`ISIN, Symbol, Name, NSE Industry`), deterministically maps to `canonical_sector`, `archetype`, `sub_sector`, and `value_chain_role` (`515` securities in `data/security_master.csv`, preserving human overrides).
2. **Global Macro Pipeline (`macro_sync.py` + `macro_feeds.py`):**
   - Syncs public US/FX/commodity FRED series and India indicators (`usd_inr`, `us_10y_yield_pct`, `in_10y_yield_pct`, `rbi_repo_rate_pct`, `us_hy_oas_bps`, `brent_crude_usd`, `usd_cny`, `india_cpi_yoy_pct`, etc.) with freshness audits (`audit_macro_freshness`).
3. **Dual-Horizon Policy Compiler & Sector Matrix (`policy_claims.py` + `sync_policy_claims`):**
   - Combines deterministic Macro×Sector transmission (`sector_matrix.py`) with Horizon 1 (`house_policy_thesis.yaml`) and Horizon 2 (`policy_claims.yaml` — `33` substring-quote-verified claims across RBI, PIB, SEBI, and Economic Survey).
4. **NSE-500 Batch Financials + Tunable Verification Graph (`pilot_equity_feed.py` + `company_workflow.py`):**
   - Baseline quantitative financials ingested via bulk CSV or `yfinance` `.NS` feed (`509` companies scored, `99.2%` coverage in `data/snapshots/latest.json`).
   - Company & niche verification runs through the 4-node LangGraph workflow parameterized by `data/analyst_query_config.yaml`, with indexed numbers strictly overriding web extracts.
5. **QA Diff Gate & Atomic Snapshot Publisher (`publish_snapshot` CLI):**
   - Compiles candidate bundle, runs QA diff gate against `latest.json`, archives JSON + `.qa.json`, and atomically promotes `data/snapshots/latest.json`.

---

## 8. Phased Build Plan (Incremental Delivery)

| Phase | Status | Goal | Key Deliverables | Verified Outcome |
| --- | --- | --- | --- | --- |
| **Phase 0: Core Engine Extraction** | **Done** | Decouple personal app DB from stateless `<200ms` scorer | `diagnostic_health.py`, `snapshot_store.py`, `diagnostic_service.py`, `POST /v1/diagnose`, `GET /v1/snapshot/status` | **298 tests passing**, `<200ms` p95 SLA met |
| **Phase 1: NSE-500 Store & Macro Pipeline** | **Done** | Replace live LLM/web runtime dependency with pre-computed grounding | `security_master_builder.py`, `macro_sync.py`, `sector_matrix.py`, `pilot_equity_feed.py`, `snapshot_publisher.py` | **509** companies scored, **99.2%** master coverage |
| **Phase 1.5: Dual-Horizon Policy & Tunable Verification** | **Done** | Fix structural vs cyclical sector conflation & generic queries | `policy_claims.py`, `policy_releases.py`, `policy_compiler.py`, `sync_policy_claims.py`, `policy_context.py`, `company_workflow.py`, `analyst_query_config.yaml` | **33** verified claims synced across PIB/RBI/SEBI/ES; **318+ tests passing** |
| **Phase 2: Multi-Broker UI, Analyst Workbench & Audit PDF** | **Next** | Turn engine into an RM acquisition + analyst tuning workflow | CDSL CAS + Zerodha/Groww/Angel parsers, Partner Branding settings, Analyst Query/Claim Tuning UI + Dry-Run Preview, 1-Screen Diagnostic UI & Branded Audit PDF | 3–5 friendly RIAs / broker RMs + analyst team run live pilot |
| **Phase 3: Pilot Hardening & SDK Packaging** | Planned | Enterprise/broker readiness | Single-container Docker image (zero external egress mode), versioned audit logs, paid fundamental API adapter | Signed design-partner LOI with a Tier-2/legacy broker or wealth desk |

---

## 9. Remaining Open Decisions (For Phase 2 `v0.3`)

1. **Unscored Tail Handling in RM Portal:** Keep v1 strictly 100% pre-computed (`unscored_tail`), or add an optional **"Enrich Unscored Small-Caps (5–10s)"** button badged `Web-Enriched (Non-Audited)` for RM meetings?
2. **Client Audit PDF Layout:** Lock a **3-page executive deliverable** (Page 1: Composite Health Score + Top 3 Risks; Page 2: US/China/India Macro & Sector Exposure Map; Page 3: Holding-by-Holding Flag Table & RM Talking Points).
