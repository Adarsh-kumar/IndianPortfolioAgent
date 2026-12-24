"""
Start the portfolio API (applies pending DB migrations first).

    python -m indian_portfolio_agent.cli.serve [--port 8000] [--reload]
"""
from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the portfolio API on localhost")
    parser.add_argument("--host", default="127.0.0.1", help="Keep this on localhost: there is no auth.")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--reload", action="store_true")
    args = parser.parse_args()

    from alembic import command
    from alembic.config import Config

    root = Path(__file__).resolve().parents[3]
    cfg = Config(str(root / "alembic.ini"))
    # Absolute, so this works from any working directory (alembic.ini's path is cwd-relative).
    cfg.set_main_option("script_location", str(root / "migrations"))
    command.upgrade(cfg, "head")

    import uvicorn

    uvicorn.run("indian_portfolio_agent.api.app:app", host=args.host, port=args.port, reload=args.reload)


if __name__ == "__main__":
    main()
