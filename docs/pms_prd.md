# Product Requirements Document: Global-Macro Retail Growth PMS

**Status:** Draft for approval (2026-12-10)
**Supersedes / extends:** [docs/rebalancing.md](rebalancing.md) and [Design_doc.md](../Design_doc.md)
**Scope:** Evolve IndianPortfolioAgent from an offline Indian policy PDF analyser + basic sleeve rebalancer into an extensible, web-first **Personal Portfolio Management System (PMS)** for an Indian retail growth investor.

---

## 1. Product Vision & Core Thesis

A retail investor allocating capital in India needs three layers working together:
1. **Top-down global macro context** across **India, the US, and China**—treating the US (rates, dollar, liquidity, tariffs, demand) and China (PPI overcapacity, credit impulse, export controls, CNY) as upstream exogenous drivers of Indian policy and sector margins.
2. **Portfolio alignment with a standard growth-investing strategy**—explicit sleeves (`Core`, `Compounders`, `Policy/Cyclical`, `Contra/Early`, `Ballast`, `Tracking`), sprawl/concentration controls, drawdown triage, and ranked capital deployment.
3. **Company-level macro & financial verification**—checking each meaningful holding and watchlist candidate for active execution velocity, cash conversion, ROCE, and growth-at-a-reasonable-price (GARP), rather than inheriting one coarse sector rating.

### Architectural Principle: Web-First Core + Pluggable Grounding
The core agent **must run end-to-end on any uploaded portfolio using live web research** whenever local indexed databases are empty or incomplete—without deleting any existing PDF extraction, ChromaDB, or `acquire/` infrastructure.

- **Today:** Web research fills missing macro indicators, US/China policy context, un-indexed sectors, and company financials.
- **Over time:** Custom indexed sources (RBI, Union Budget, NITI Aayog, FRED, DGTR, Screener financials, NSE bhavcopy) plug into the same `ContextProvider` interfaces—progressively replacing web estimates with audited deterministic data, reducing hallucination, and enabling look-ahead-safe backtesting (`allow_web=False`).

---

## 2. Non-Goals & Guardrails

- **Not a US equity stock-picker:** The investable equity universe remains **Indian equities (plus global ETFs held by an Indian investor)**. US and China are tracked strictly as macro/policy/supply-chain transmission drivers.
- **Not a high-frequency trading or intraday bot:** Designed for quarterly portfolio reviews, fresh capital deployment, and ongoing watchlist evaluation.
- **Not financial advice:** Research outputs carry no regulatory standing.
- **Code-decides invariant:** LLMs extract cited evidence and qualitative context; **deterministic Python modules decide** all stages, macro regimes, flags, sleeves, position caps, and trim/deployment ranks. Uncited numeric claims reset to neutral (`0` or `1`).

---

## 3. Target User & Existing Baseline

### What Already Exists in the Repo
- **Policy ingestion & vector store:** Font-aware PDF parser (`parse/`), structured Economic Survey extraction (`echapter_2022`–`2026`, 2,363 records in ChromaDB with `policy_lever` & `lever_direction` tags), and `acquire/` manifest (`data/corpus/manifest.db` with `published_date` / `date_basis`).
- **Sector analysis (`graph/nodes.py`, `analysis/evidence.py`, `analysis/axes.py`):** 4-node LangGraph (`gap_analysis → web_research → sector_analysis → report`) producing evidence stage (`0–4`), execution score (`0–100`), and 4 macro axes (`trade_tariff`, `regulatory_pricing`, `monetary_credit`, `fiscal_demand`).
- **Portfolio app (`portfolio/`, `db/`, `api/`, `web/`):** Groww `.xlsx` parser, SQLite + Alembic migrations (`0001`–`0002`), ISIN→sector mapping, 5/25 sleeve rebalancing (`POST /api/rebalance`), and React holdings UI.

### Key Gaps Addressed by This PRD
1. `graph/nodes.py` aborts or skips sectors when ChromaDB lacks records, and has no US/China macro layer or quantitative indicator series.
2. All 15 BUY-rated sectors collapse into one `policy` sleeve regardless of value-trap risk, cash conversion, or contra sizing.
3. Zero company-level financial/execution metrics (`ROCE`, `CFO`, `WC days`, `YoY growth`, `forward EV/EBITDA`) and no watchlist / capital-deployment engine.
4. No filter separating sub-₹50,000 active tracking positions from real capital allocations.
5. `risk_band`, `external_values`, and company/macro caches are not persisted; `web/` has no Rebalance / Macro / Scorecard views.

---

## 4. Functional Requirements

### FR-1: Tracking Position Filter & Portfolio Hygiene
- **Tracking bucket:** Any holding with `max(buy_value, closing_value) < min_analysis_inr` (default `₹50,000`, configurable) is classified into the **`tracking`** sleeve.
  - Using `max(buy_value, closing_value)` prevents meaningful losers (e.g., ₹1.2L invested down to ₹32k) from hiding in `tracking`.
  - `tracking` holdings are displayed separately in portfolio views and **skipped** by deep company LLM research and active concentration (`1/HHI`) calculations.
- **ETF recognition (`portfolio/sleeves.py`):** Recognize funds both by name regex and by Indian fund ISIN prefix (`INF*`), with manual sleeve override preserved.
- **Sprawl & tail-position checks:** Flag when active direct stock count exceeds `target_max_holdings` (default `30`), and list sub-`1.5%` active holdings as candidates for consolidation or promotion.

### FR-2: Standard Growth-Portfolio Sleeves & Strategy Rules
Replace the binary `policy` / `option` direct-stock split with a configurable `StrategyProfile` (`portfolio/allocation.py`):

| Sleeve | Definition | Default Target (Medium Band) | Single-Stock Cap |
|---|---|---|---|
| `core` | Broad index & factor ETFs (including global index ETFs) | 45% | — |
| `compounders` | Stage 3–4 sectors + Company GARP Stage 3–4 (active growth, ROCE, cash conversion) | 25% | `min(8%, company_cap, sector_cap)` |
| `policy_cyclical` | Stage 2–4 macro/capex/rate-cycle beneficiaries (Stage 2 company or cyclical growth) | 15% | `min(4–6%, company_cap)` |
| `contra_early` | Stage 0–1, turnaround, `HOLD`, or `value_trap_risk` / `qual_without_cash` bets | 5% (hard ceiling 15%) | `2.0%` |
| `ballast` | Debt, FDs, gold, liquid funds (incl. `external_values`) | 10–20% (band-dependent) | — |
| `tracking` | Positions `< min_analysis_inr` (excluded from targets & caps) | Unconstrained | Excluded |

*(Exact percentages per `low` / `medium` / `high` risk band must sum to 100% across `core`, `compounders`, `policy_cyclical`, `contra_early`, `ballast` and remain tunable constants tested in CI.)*

Additional pure-Python portfolio rules:
- **Drawdown / Loser Triage:** Flag active holdings with `unrealised_pnl_pct <= -25%` paired with `value_trap_risk`, `qual_without_cash`, or `HEADWIND` macro regime (`"review thesis — avoid averaging down on broken cash/growth"`).
- **Macro-Factor Cluster Concentration:** In addition to the 20% single-sector limit, group direct holdings by shared upstream macro exposure (e.g., *China Import/Dumping*, *RBI Rate/Credit*, *Govt Capex/EPC*, *USD Exporters*) and warn when any cluster exceeds a configurable threshold (default `30%` of direct equity).
- **Deployment Ranker ("Next ₹X"):** Given underweight sleeves, existing holdings below cap, and optional `watchlist` candidates, rank buy/add ideas deterministically by `(sleeve_gap_fit, company_score, garp_cushion, macro_tailwind)`.

### FR-3: 3-Country Global Macro Context (`India + US + China`)
Introduce `GlobalMacroBrief` covering **3 pillars** with provenance (`indexed` vs `web`) and `as_of_date`:

1. **India Indicators & Policy:** RBI repo & stance, 10Y G-Sec yield, CPI (headline/core), sectoral bank credit growth, Union capex YTD disbursal vs. BE, net FPI vs. DII flows, INR/USD, Manufacturing/Services PMI.
2. **US Transmission Drivers:** Fed Funds rate, US 2Y & 10Y yields, **IN–US 10Y spread**, US 10Y real TIPS yield, DXY, US HY Credit Spread (OAS), US Core PCE / ISM PMI, Brent crude, US tariff / BIS / USFDA actions.
3. **China Supply-Side Drivers:** China PPI YoY (factory-gate deflation / dumping proxy), Credit Impulse (TSF) / stimulus stance, USD/CNY, MOFCOM critical-mineral/API export controls, and India DGTR anti-dumping / QCO mirror actions.

Deterministic code (`analysis/macro_regime.py`) derives 4 regime flags from these values:
- `rates_carry_regime` (`EASING` / `NEUTRAL` / `TIGHT_NARROW_CARRY`)
- `liquidity_flow_regime` (`RISK_ON` / `NEUTRAL` / `RISK_OFF`)
- `domestic_growth_credit` (`ACCELERATING` / `STEADY` / `SLOWING`)
- `china_supply_commodity` (`BENIGN` / `DUMPING_HEADWIND` / `INPUT_INFLATION`)

### FR-4: Non-Blocking Sector Analysis (Web-First + Indexed Grounding)
- Refactor [`graph/nodes.py`](../src/indian_portfolio_agent/graph/nodes.py) so ChromaDB is **optional, not fatal**:
  - If `structured_records` exists and has records for a sector, load `retrieve_sector_dossier(...)` as `indexed` context.
  - If ChromaDB is absent or has 0 records for a sector, skip straight to targeted web research (`allow_web=True`) rather than aborting or returning `None`.
- Inject `GlobalMacroBrief` into `gap_analysis_node` and `sector_analysis_node` so sector axes (`trade_tariff`, `regulatory_pricing`, `monetary_credit`, `fiscal_demand`) reflect US and China drivers consistently across all sectors.

### FR-5: Company-Level Learning-System & GARP Scorecard (Holdings + Watchlist)
Pure scoring module (`analysis/company_scorecard.py`) evaluating active holdings (`>= ₹50,000`) and watchlist candidates across **6 dimensions** (`0–3`, cited evidence required for `>= 2`):

| Dimension | Weight | What It Tests |
|---|---:|---|
| `execution_growth` (**E**) | 25% | Active YoY revenue & EBITDA growth (`<12%` = 1; `15–25%` = 2; `>25%` + margin expansion = 3) |
| `cash_conversion` (**C**) | 20% | CFO/EBITDA & working-capital/debtor days (`0` = negative CFO or `>250` WC days; `1` = `>150` debtor days / negative FCF; `2` = solid CFO; `3` = strong CFO + positive FCF) |
| `qualification` (**Q**) | 15% | Regulatory/OEM approvals, process recipes, build-to-spec / IP moat |
| `repeatability` (**R**) | 15% | Commercial utilisation, repeat programs / LTSAs, rising asset turns |
| `garp_valuation` (**G**) | 15% | Forward EV/EBITDA relative to growth (**capped at `1` by code if `E <= 1`** so cheap stagnant stocks never score as value) |
| `roce_discipline` (**Ro**) | 10% | Capital efficiency (`<8%` = 0; `8–12%` = 1; `12–18%` = 2; `>18%` = 3) |

Plus company-level **macro exposure tags** (reported alongside metrics):
- `export_revenue_pct` / `us_exposure`, `import_china_dependence`, `govt_capex_reliance`, `rate_leverage_sensitivity`, `key_regulatory_overhang`.

**Deterministic Gates & Flags:**
- **Company Stage (0–4):** `1` (`Q >= 2`) → `2` (`+ R >= 2`) → `3` (`+ E >= 2 and C >= 2`) → `4` (`+ Ro >= 2 and G >= 2`).
- **Automatic Flags:**
  - `value_trap_risk`: `E <= 1` and (`C <= 1` or `Ro <= 1`)
  - `qual_without_cash`: `Q >= 2` and `C <= 1`
  - `priced_for_perfection`: `G == 0` (`>65x` LTM or `>40x` forward EV/EBITDA)
- **Company Position Cap:** `STAGE_CAP[stage] * VAL_MULT[G]` (`0.67x` if `G=0`, `0.85x` if `G=1`, `1.0x` if `G>=2`), further bounded by `sector_cap` and `8.0%`.
- **Web Confidence Discount (Optional/Configurable):** Metrics sourced solely from `web` carry a `"web"` provenance tag (vs. `"indexed"` from verified CSV/filings) so users see which figures need filing verification.

### FR-6: Extensible `ContextProvider` Abstraction & Caching
All three research levels (`Macro`, `Sector`, `Company`) use a uniform provider protocol:
- **Inputs:** `(query_key, as_of_date, allow_web: bool)`
- **Resolution order:**
  1. Check local indexed store (`macro_indicators`, `structured_records`, `company_metrics`).
  2. Check local research cache (`SQLite` or JSON cache) within TTL (Macro: `7d`, Sector: `30d`, Company: `90d` / quarterly, bypassable with `force_refresh=True`).
  3. If missing/incomplete and `allow_web=True`, run targeted OpenRouter web search and persist extracted facts + citations + timestamps.
  4. If `allow_web=False` (backtest mode), fail/omit gracefully without touching live web (preserving look-ahead safety).

### FR-7: Unified Portfolio Orchestration, Persistence & UI
- **Persist user state in SQLite (Alembic `0003+`):**
  - `portfolio_profiles`: `risk_band`, `external_values`, `min_analysis_inr`, `target_max_holdings`
  - `watchlist_items`: `(user_id, symbol_or_isin, name, sector, notes)`
  - `research_cache` / `company_scorecards`: cached macro/company assessments with provenance & timestamps
- **Unified Endpoints & CLI:**
  - `POST /api/analyse-portfolio` & `python -m indian_portfolio_agent.cli.analyse-portfolio`: runs Level 1 → 2 → 3 (concurrently for active holdings + watchlist) → Portfolio Alignment Engine, saving `outputs/PORTFOLIO-RUN-*.json`.
  - Keep existing `/api/portfolio`, `/api/rebalance`, `/api/holdings/*` backwards-compatible.
- **React UI (`web/`):** Add permanent views for **Macro Cockpit (IN/US/China)**, **Rebalance & Ideology Alignment**, **Company Scorecards & Watchlist**, and **Deployment Plan** (replacing one-off standalone HTML artifacts).

---

## 5. Non-Functional Requirements

- **Architecture boundaries (`CLAUDE.md`):** Pure decision logic (`analysis/*`, `portfolio/risk.py`, `portfolio/rebalance.py`) must stay free of FastAPI/SQLAlchemy/network imports so unit tests run in `< 3s`.
- **Performance & cost control:**
  - Filtering `< ₹50,000` positions + 3-tier caching keeps routine portfolio re-runs fast (`< 5s` cached; `~1–3 min` with `ThreadPool`/async concurrency on fresh quarter refresh).
- **Security & privacy:** API keys stay in gitignored `.env`; personal Groww statements and SQLite DBs remain in gitignored `samples/` and `data/`; client names/codes in statements are never stored.
- **Auditability:** Every output figure links to its `provenance` (`indexed` doc/page/table vs. `web` citation URL + timestamp).

---

## 6. Milestone Roadmap & Acceptance Criteria

### Milestone 1 — Pure Core & Strategy Contracts *(No LLM/API/UI changes yet)*
- **Deliverables:**
  - `analysis/macro_regime.py` (IN/US/China indicator schema + deterministic regime classifier)
  - `analysis/company_scorecard.py` (`E/C/Q/R/G/Ro` scorer, GARP cap rule, `value_trap_risk` / `qual_without_cash` / `priced_for_perfection` flags, `company_cap_pct`)
  - Updated `portfolio/allocation.py`, `portfolio/sleeves.py` (`INF*` ETF fix + `tracking` filter), `portfolio/rebalance.py` (standard growth sleeves, loser triage, sprawl check, factor clusters, deployment ranker)
  - Comprehensive unit tests with arithmetic comments (`tests/test_company_scorecard.py`, `tests/test_macro_regime.py`, updated `tests/test_rebalance.py`)
- **Acceptance criteria:** Full `pytest` passes offline with 0 regressions; hand-worked test cases prove `Concord`-like inputs trigger `value_trap_risk`, `< ₹50k` routes to `tracking`, and `Compounders` rank ahead of `Contra` for deployment.

### Milestone 2 — Web-First Extensible Agent & Unified Portfolio Run
- **Deliverables:**
  - `ContextProvider` interfaces + research cache + provenance tags (`indexed` vs `web`, `allow_web` flag)
  - `GlobalMacroBrief` (IN + US + China) researcher
  - Non-blocking `graph/nodes.py` (works with or without ChromaDB records)
  - Concurrent `CompanyAnalyst` (active holdings `>= ₹50k` + watchlist)
  - Alembic migration `0003` (`portfolio_profiles`, `watchlist_items`, `company_metrics` / `research_cache`)
  - `POST /api/analyse-portfolio` + `cli/analyse-portfolio` producing `outputs/PORTFOLIO-RUN-*.json`
- **Acceptance criteria:** Running `analyse-portfolio` on your 49-holding statement executes cleanly in 1 command (skipping the 6 `< ₹50k` tracking stocks, reusing 1 `GlobalMacroBrief`, and producing full provenance-tagged output); works both with populated `data/vector_db/` and against an empty temp `data/` directory.

### Milestone 3 — Permanent PMS Cockpit (`web/`) + Custom Grounding Plugins
- **Deliverables:**
  - Updated OpenAPI types (`scripts/export_openapi.py`) + React tabs in `web/` (Macro Cockpit, Alignment & Rebalance, Holdings/Scorecards, Watchlist & Deployment)
  - First custom indexed plugins plugged into the Milestone-2 provider slots:
    - `macro_indicators` sync (`FRED` US/China series + `RBI`/`NSDL`/`MOSPI`/`CGA` India series)
    - `rbi_policy`, `union_budget`, `dea_mer`, and `dgtr` extraction into `structured_records`
    - Deterministic `company_metrics` CSV/Screener importer + NSE price history (`risk.risk_contributions`) + Groww trade-book LTCG/STCG lots + prediction log (Brier scoring).
- **Acceptance criteria:** Custom indexed providers reduce web-only fields without modifying the pure scoring/rebalance core, and backtest mode (`allow_web=False`) runs deterministically using `published_date`.
