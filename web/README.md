# Portfolio web app

React + TypeScript (Vite) frontend for the portfolio API in `src/indian_portfolio_agent/api/`.

## Run

One-time setup (from the repo root):

```bash
python3 -m venv .venv && .venv/bin/pip install -e .
```

Then start everything with one command (works from any directory, venv activated or not):

```bash
bash scripts/dev.sh      # API on http://127.0.0.1:8000, UI on http://localhost:5173
```

Or run the two halves yourself, in two terminals. Use the venv's Python explicitly: a bare
`python` is usually the system one, which doesn't have this project installed
(`No module named 'indian_portfolio_agent'`).

```bash
# terminal 1, from the repo root (applies DB migrations, no auth: keep it on localhost)
.venv/bin/python -m indian_portfolio_agent.cli.serve

# terminal 2
cd web && npm install && npm run dev
```

Upload the Groww holdings `.xlsx` in the UI. Data lives in `data/app.db` (override with `IPA_DATABASE_URL`).
Sector auto-classification uses the OpenRouter key from `.env` (`IPA_OPENROUTER_API_KEY`); without one,
holdings land as `Unmapped` and you pick the sector by hand in the side panel.

## After changing API schemas

```bash
cd web && npm run gen:api   # re-exports the OpenAPI spec and regenerates src/api/schema.d.ts
```

`src/api/schema.d.ts` is generated and git-ignored; run this once after cloning.

## Notes
- TypeScript is pinned to 5.x because `openapi-typescript` needs the compiler API that TS 7 removed.
- TanStack Table is pinned to v8.
