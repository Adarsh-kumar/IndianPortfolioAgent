#!/usr/bin/env bash
# Start the portfolio API (:8000) and the web UI (:5173) together. Ctrl-C stops both.
# Always uses the project's .venv, so it works whether or not the venv is activated,
# and from any working directory.
#
#   bash scripts/dev.sh
set -euo pipefail

cd "$(dirname "$0")/.."
PY=".venv/bin/python"
API_PORT="${API_PORT:-8000}"

if [ ! -x "$PY" ]; then
  echo "No .venv found. Create it first:" >&2
  echo "  python3 -m venv .venv && .venv/bin/pip install -e ." >&2
  exit 1
fi
if ! "$PY" -c "import indian_portfolio_agent, fastapi, sqlalchemy" 2>/dev/null; then
  echo "The project (or its API dependencies) is not installed in .venv. Run:" >&2
  echo "  .venv/bin/pip install -e ." >&2
  exit 1
fi
if lsof -nP -iTCP:"$API_PORT" -sTCP:LISTEN >/dev/null 2>&1; then
  echo "Port $API_PORT is already in use. Stop the other process or run: API_PORT=8001 bash scripts/dev.sh" >&2
  echo "(the UI proxies to :8000, so if you change the port also edit web/vite.config.ts)" >&2
  exit 1
fi

mkdir -p logs
"$PY" -m indian_portfolio_agent.cli.serve --port "$API_PORT" > logs/api.log 2>&1 &
API_PID=$!
trap 'kill "$API_PID" 2>/dev/null || true' EXIT INT TERM

# Wait for the API (migrations run first) so a startup failure is reported here, not as UI errors.
for _ in $(seq 1 40); do
  if curl -fs -m 1 "http://127.0.0.1:$API_PORT/api/health" >/dev/null 2>&1; then break; fi
  if ! kill -0 "$API_PID" 2>/dev/null; then
    echo "API failed to start. Last lines of logs/api.log:" >&2
    tail -20 logs/api.log >&2
    exit 1
  fi
  sleep 0.5
done
if ! curl -fs -m 1 "http://127.0.0.1:$API_PORT/api/health" >/dev/null 2>&1; then
  echo "API did not become healthy in time. See logs/api.log" >&2
  exit 1
fi
echo "API  ready: http://127.0.0.1:$API_PORT   (log: logs/api.log)"

cd web
[ -d node_modules ] || npm install
echo "UI   starting: http://localhost:5173"
npm run dev
