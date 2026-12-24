# IndianPortfolioAgent: notes for Claude Code

Macro/policy research agent for Indian equities (LangGraph) plus a portfolio app (FastAPI +
SQLite + React). Read `README.md` for the overview and `docs/rebalancing.md` for the newest work
(evidence stages, sleeves, rebalancing). Start with its "Verification status" and "Backlog".

## Commands (run from the repo root; use the project venv)

```bash
.venv/bin/python -m pytest -q                       # full suite
.venv/bin/python -m pytest tests/test_rebalance.py  # one file
.venv/bin/pip install -e ".[dev]"                   # if pytest/httpx are missing
.venv/bin/alembic upgrade head                      # DB migrations (the API also runs them on startup)
bash scripts/dev.sh                                 # API :8000 + web UI :5173
.venv/bin/python -m indian_portfolio_agent.cli.analyse --sector "Defence"   # needs IPA_OPENROUTER_API_KEY
.venv/bin/python scripts/export_openapi.py          # after API changes, refresh web/openapi.json
```

Python >= 3.11. Settings come from `IPA_*` env vars or `.env` (see `config/settings.py`).

## Conventions

- Decision logic lives in pure modules with no FastAPI/SQLAlchemy imports (`analysis/evidence.py`,
  `portfolio/risk.py`, `portfolio/rebalance.py`), so it can be tested fast. Keep it that way.
- The LLM reports evidence; code decides stage, position caps and actions. Never let a model
  choose a position size.
- Tunable numbers: `portfolio/allocation.py` and the constants at the top of `analysis/evidence.py`.
- Tests that assert numbers should show the arithmetic in a comment.
- Tests must not touch the real `outputs/` or `data/`: use the `outputs_dir` dependency override
  and in-memory SQLite, as in `tests/test_rebalance_api.py`.

## Working-tree warning

The repo has a lot of uncommitted work (much of `api/`, `db/`, `portfolio/`, `web/`, `acquire/`
is untracked). Check `git status` before committing and do not sweep unrelated files into a commit.

## Not financial advice

Ratings, stages and caps are research outputs with no regulatory standing.
