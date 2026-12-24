# Portfolio rebalancing and evidence stages

Handoff doc for whoever (human or Claude Code) continues this work. Written 2026-12-08.
Read "Verification status" and "Backlog" first.

## Why

Two problems the policy agent did not address:

1. **Buying on the announcement.** A rating says "BUY" but not how far the policy has actually
   been executed, so position size cannot follow the evidence.
2. **An unbalanced book.** All-contrarian misses execution winners; all-growth chases the current
   winner and ruins accumulation. There was no quantitative way to see or fix either.

Not financial advice. Ratings, stages and caps are AI-assisted research outputs with no
regulatory standing. Treat the numbers in `allocation.py` as starting points to tune, not
recommendations.

## How it works

```
sector analysis (LLM)                      holdings (Groww statement)
  scores 4 evidence questions 0-3             ISIN, name, value, buy value
        |                                            |
        v                                            v
  analysis/evidence.py  -- code derives -->  portfolio/sleeves.py  (sleeve per holding)
    stage 0-4, execution score,                      |
    max position %  -> outputs/RUN-*.json            v
                                              portfolio/rebalance.py  -> POST /api/rebalance
                                                sleeve drift, position caps, concentration
```

### 1. Evidence stages (`analysis/evidence.py`)

The model reports what it found for four questions, each scored 0-3 with a cited figure:
**policy** (announced) -> **funding** (money moving) -> **conversion** (orders / capacity) ->
**earnings** (visible in results). **Code, not the model, decides the stage**: a stage is reached
only if it and every earlier question scored >= 2. A score of 2+ with no cited evidence is
capped at 1. Same evidence always gives the same stage.

| Stage | Name | Max single position (before rating/confidence factors) |
|---|---|---|
| 0 | No evidence | 0% |
| 1 | Announced | 1% |
| 2 | Funded | 2% |
| 3 | Converting | 4% |
| 4 | Earnings confirmed | 6% |

The cap is multiplied by a rating factor (STRONG_BUY/BUY 1.0, HOLD 0.5, CAUTIOUS 0.25, AVOID 0)
and a confidence factor (HIGH 1.0, MEDIUM 0.75, LOW 0.5). Unknown labels use 0.5.
`execution_score` is a 0-100 weighted composite (weights 10/25/30/35).

The prompt text and JSON schema fragment live in `evidence.py` and are spliced into
`graph/nodes.py` (`_INVESTABILITY_SYSTEM`). The sector analysis call runs at temperature 0.

### 2. Sleeves (`portfolio/sleeves.py`, `portfolio/allocation.py`)

| Sleeve | What it holds |
|---|---|
| core | broad-index and factor funds/ETFs |
| policy | direct stocks in sectors at stage >= 2 rated BUY/STRONG_BUY |
| option | direct stocks in any other analysed sector: early-stage or contrarian bets, sized small |
| ballast | gold, silver, liquid, gilt, bond funds; debt held outside the statement |

Derivation: funds are recognised by name (ETF/BEES/INDEX/FUND/NIFTY/SENSEX; a gold/silver/
liquid/gilt/bond word as well makes it ballast). Direct stocks follow their sector's latest
analysis (`load_sector_views` reads `outputs/RUN-*.json`, newest run wins per sector). A
stock whose sector has no *staged* analysis is `unassigned`. A manual choice
(`PUT /api/holdings/{isin}/sleeve`, stored in `holding_sleeves`) always wins.

### 3. Targets and bands (`allocation.py`, `risk.band_breach`)

Share of the WHOLE portfolio, including assets held outside the statement:

| Band | core | policy | option | ballast |
|---|---|---|---|---|
| low | 60 | 12 | 5 | 23 |
| medium | 47 | 23 | 10 | 20 |
| high | 35 | 35 | 15 | 15 |

Rebalance trigger is the 5/25 rule: a sleeve with target >= 20% is out of band at 5 percentage
points; a smaller sleeve at 25% of its own target. Review quarterly, trade only on a breach.

### 4. Position caps

Direct stocks only. Cap = min(8% single-stock limit, sleeve/evidence cap): option-sleeve stocks
2%, policy-sleeve stocks the sector's `max_position_pct`. Over a cap, the suggested trim is
min(excess, one third of the position): cut a winner back, do not sell it out.

### 5. Concentration

Over direct stocks only (a fund is already diversified): effective number of holdings and of
sectors (1/HHI), top-3 share, sector shares with a 20% limit flag.

## API

`POST /api/rebalance?snapshot_id=<optional>`

```json
{"risk_band": "medium", "external_values": {"ballast": 250000}}
```

`external_values` is rupees held outside the statement, by sleeve. Targets cover the whole
portfolio, so leaving it out makes ballast look empty. Returns `null` before any upload, 404 for
an unknown snapshot, 422 for bad input. Response: `sleeves`, `positions` (with
`sleeve_source` manual/derived), `position_flags`, `concentration`, `actions`, `notes`
(see `api/schemas.py: RebalanceOut`). It changes nothing despite being a POST.

`PUT /api/holdings/{isin}/sleeve` with `{"sleeve": "core|policy|option|ballast|auto"}`;
`auto` clears the manual choice.

After changing the API, regenerate the frontend types: `python scripts/export_openapi.py`.

## Code map

| File | Role | Imports web/DB? |
|---|---|---|
| `analysis/evidence.py` | score -> stage, execution score, cap; prompt text | no |
| `portfolio/allocation.py` | sleeves, targets, limits, band constants | no |
| `portfolio/risk.py` | HHI, effective N, top-N, risk contributions, band test | no |
| `portfolio/sleeves.py` | load latest analysis per sector; default sleeve | no |
| `portfolio/rebalance.py` | build the report from in-memory positions | pydantic schemas only |
| `portfolio/rebalance_service.py` | load snapshot, securities, overrides; call the builder | SQLAlchemy |
| `api/app.py` | `POST /api/rebalance`, `PUT /api/holdings/{isin}/sleeve`, `outputs_dir` seam | FastAPI |
| `db/models.py` | `HoldingSleeve` | SQLAlchemy |
| `migrations/versions/0002_holding_sleeves.py` | creates `holding_sleeves` | Alembic |

Tests: `test_evidence.py`, `test_risk.py`, `test_sleeves.py`, `test_rebalance.py` (pure, fast),
`test_rebalance_api.py` (FastAPI + SQLite, same fixture pattern as `test_portfolio_api.py`).

## Verification status (as of writing)

- **Ran and passed (65 tests):** `test_evidence.py`, `test_risk.py`, `test_sleeves.py`,
  `test_rebalance.py`, in a sandbox with Python 3.13 and pydantic. Expected values were worked
  out by hand.
- **Never run:** `tests/test_rebalance_api.py`, migration `0002`, the full project suite in the
  project venv, and a live analysis with the new evidence prompt. The sandbox had no
  fastapi/sqlalchemy and no network. `api/app.py` and `rebalance_service.py` were checked only
  with stubbed libraries and a fake session.
- **Do this first:**
  1. `.venv/bin/python -m pytest -q` (install dev extras if needed: `.venv/bin/pip install -e ".[dev]"`).
  2. `.venv/bin/alembic upgrade head` (the API also runs migrations on startup, see `cli/serve.py`).
  3. `.venv/bin/python -m indian_portfolio_agent.cli.analyse --sector "<a sector you hold>"`
     and check the response contains a sensible `evidence` block and `evidence_stage`. If the
     model omits the block or truncates, stage becomes 0 with a `stage_notes` entry.
  4. Start the API (`bash scripts/dev.sh`) and `POST /api/rebalance` against a real upload.
- `max_tokens` for the sector analysis was raised 3000 -> 4000 to make room for the evidence
  block. Confirm no responses are truncated.

## Known limitations

- **Existing `outputs/RUN-*.json` predate stages**, so every direct stock is `unassigned` until
  the analysis is re-run for the sectors you hold.
- **Stage is per sector, not per company.** Every stock in a sector shares its cap.
- **No purchase dates** in the Groww statement, so tax on a trim cannot be estimated. Notes tell
  the user to trim lots held over 12 months first.
- **No price history**, so concentration is weight-based, not correlation-based, and
  `risk.risk_contributions` is not wired in.
- **Sleeve-by-name heuristic** for funds can be wrong; the manual override exists for that.
- **External values and risk band are per request**, not stored. `risk_band` in `ResearchState`
  is still unused by the graph.
- **Sector is one LLM guess per ISIN** (`portfolio/sectors.py`); a wrong sector gives a wrong
  sleeve and cap.
- **Two years of market history is too short to tune parameters on.** Keep rules simple.

## Backlog (suggested order)

1. Do the verification steps above and fix whatever fails.
2. Re-run `analyse` for held sectors so stages exist; review the evidence scores against the
   sources they cite. This is the real test of the prompt.
3. **Prediction log and scoring.** Store each quarter's stage/rating per sector and score it
   against a later outcome (decide the outcome: next-period sector excess return, or earnings
   estimate revisions). Use a Brier score on stated probabilities. This tells you whether the
   agent has an edge. Use `published_date` from the acquire corpus so the backtest is
   look-ahead safe (see `docs/corpus_acquisition.md`).
4. **Tax lots.** Add a trade-book import carrying purchase dates; make trims LTCG/STCG-aware
   (rates change in Budgets: check current ones, do not hard-code).
5. **Price history** (e.g. NSE bhavcopy) -> covariance -> wire `risk.risk_contributions`;
   replace the sector-as-correlation proxy with real correlation clusters.
6. **Stage per company** using order books, capacity and filings, not just sector evidence.
7. **Web view** for the rebalance report (regenerate `web/openapi.json` first).
8. Persist external values and the user's risk band; use `risk_band` in the graph.

## Conventions

- Keep decision logic in pure modules (no FastAPI/SQLAlchemy imports) so it is testable without
  the web stack. `rebalance.py` and `risk.py` are the model for this.
- The model reports evidence; **code decides** stage, caps and actions. Do not let an LLM pick a
  position size.
- Tunable numbers live in `allocation.py` and the constants at the top of `evidence.py`, with a
  test that every risk band sums to 100.
- Money is rounded to 2 decimals and percentages to 2 decimals at the output boundary only.
- Tests for expected numbers should state the arithmetic in a comment.
