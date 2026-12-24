"""
CLI entry point for running the unified Global-Macro -> Sector -> Company -> Portfolio analysis.

Usage:
    python -m indian_portfolio_agent.cli.analyse-portfolio [--risk-band medium] [--force-refresh] [--no-web]
"""
from __future__ import annotations

import argparse
from pathlib import Path

from rich.console import Console
from rich.table import Table

from indian_portfolio_agent.api import schemas
from indian_portfolio_agent.db.models import DEFAULT_USER_ID
from indian_portfolio_agent.db.session import _default_sessionmaker
from indian_portfolio_agent.portfolio import pms_service
from indian_portfolio_agent.store.paths import ensure_dirs

console = Console()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run unified PMS portfolio analysis (IN+US+China macro -> sectors -> companies)")
    parser.add_argument("--risk-band", choices=["low", "medium", "high"], default=None)
    parser.add_argument("--min-inr", type=float, default=None, help="Tracking floor (default 50000)")
    parser.add_argument("--snapshot-id", type=int, default=None)
    parser.add_argument("--force-refresh", action="store_true", help="Bypass TTL caches")
    parser.add_argument("--no-web", action="store_true", help="Disable live web search (indexed/cached only)")
    parser.add_argument("--skip-companies", action="store_true", help="Skip company-level web drill-down")
    args = parser.parse_args()

    paths = ensure_dirs()
    body = schemas.AnalysePortfolioIn(
        risk_band=args.risk_band,
        min_analysis_inr=args.min_inr,
        force_refresh=args.force_refresh,
        allow_web=not args.no_web,
        run_company_analysis=not args.skip_companies,
    )

    with _default_sessionmaker()() as session:
        res = pms_service.analyse_portfolio(
            session, DEFAULT_USER_ID, paths.outputs_dir, body, snapshot_id=args.snapshot_id
        )

    if res is None:
        console.print("[yellow]No holdings snapshot uploaded yet.[/yellow]")
        return

    m = res.macro
    console.print(f"\n[bold cyan]Global Macro Regime ({m.as_of_date})[/bold cyan]")
    console.print(
        f"  Rates/Carry: [bold]{m.rates_carry_regime}[/bold] | "
        f"Liquidity/Flows: [bold]{m.liquidity_flow_regime}[/bold] | "
        f"Growth/Credit: [bold]{m.domestic_growth_credit}[/bold] | "
        f"China/Commodities: [bold]{m.china_supply_commodity}[/bold]"
    )
    for alert in m.alerts:
        console.print(f"  [yellow]! {alert}[/yellow]")

    a = res.alignment
    table = Table(title=f"Growth Portfolio Alignment ({a.risk_band}, ₹{a.total_value:,.0f})")
    table.add_column("Sleeve", style="cyan")
    table.add_column("Target %", justify="right")
    table.add_column("Actual %", justify="right")
    table.add_column("Value ₹", justify="right")
    table.add_column("Action", style="bold")
    for s in a.sleeves:
        table.add_row(
            s.sleeve,
            f"{s.target_pct:.0f}%" if s.target_pct is not None else "—",
            f"{s.actual_pct:.1f}%",
            f"{s.value:,.0f}",
            s.action,
        )
    console.print()
    console.print(table)
    console.print(
        f"\nActive direct stocks: {a.active_direct_count} (eff {a.effective_holdings}) | "
        f"Tracking (<floor): {len(a.tracking_holdings)} | "
        f"Loser triage: {len(a.loser_triage)} | "
        f"Cap flags: {len(a.position_flags)}"
    )
    if res.artifact_path:
        console.print(f"[dim]Unified report saved: {res.artifact_path}[/dim]")


if __name__ == "__main__":
    main()
