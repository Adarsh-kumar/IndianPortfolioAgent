"""
CLI tool for end-to-end single-stock Quant + Qual + Macro diagnostic.

Usage:
    python -m indian_portfolio_agent.cli.analyse_stock --stock AARTIIND
    python -m indian_portfolio_agent.cli.analyse_stock --stock INE769A01020 --verify --force
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from rich.console import Console
from rich.table import Table

from indian_portfolio_agent.db.session import _default_sessionmaker
from indian_portfolio_agent.portfolio.snapshot_store import load_bundle_from_file
from indian_portfolio_agent.portfolio.stock_service import (
    diagnose_single_stock,
    verify_single_stock,
)
from indian_portfolio_agent.store.paths import ensure_dirs

console = Console()


def render_stock_report(dossier: dict) -> None:
    console.print(
        f"\n[bold cyan]{dossier['name']}[/bold cyan] ({dossier['symbol'] or dossier['isin']}) · "
        f"[bold]{dossier['sector']}[/bold] / {dossier['sub_sector'] or 'general'} "
        f"[{dossier['value_chain_role'] or 'all'}]"
    )
    console.print(
        f"Stage: [bold]{dossier.get('company_stage')}[/bold] · "
        f"Learning Score: [bold]{dossier.get('learning_score')}[/bold] · "
        f"Data Mix: [bold]{dossier['data_mix']}[/bold] ({dossier['enrichment_tier']}) · "
        f"Cap: {dossier.get('company_cap_pct')}%"
    )

    if sv := dossier.get("sector_view"):
        console.print(
            f"\n[bold]Top-Down Sector View:[/bold] {sv['rating']} (Stage {sv['stage']}, "
            f"Macro {sv['net_macro_score']:+.1f}, Structural {sv['structural_theme']} {sv['structural_score']:+.1f})"
        )
        for cite in sv.get("policy_citations") or []:
            console.print(f"  • {cite}")

    if sse := dossier.get("sub_sector_execution"):
        console.print(
            f"\n[bold]Sub-Sector Execution:[/bold] {sse['execution_verdict']} "
            f"(Top-Down {sse['top_down_score']:+.1f} vs Peer {sse['bottom_up_execution']}, n={sse['constituent_count']})"
        )
        console.print(f"  {sse['verdict_note']}")

    if dims := dossier.get("dimensions"):
        tbl = Table(title="Learning-System Dimensions")
        tbl.add_column("Dimension", style="cyan")
        tbl.add_column("Score", justify="right")
        tbl.add_column("Evidence")
        for k, d in dims.items():
            tbl.add_row(k, str(d.get("score")), str(d.get("evidence") or ""))
        console.print(tbl)

    if checks := dossier.get("policy_promise_checks"):
        console.print("\n[bold]Qualitative Policy-Promise Checks:[/bold]")
        for chk in checks:
            console.print(f"  - [{chk['status'].upper()}] {chk['claim_or_theme']}: {chk['evidence']}")

    if risks := (dossier.get("risk_transmission") or {}).get("triggered_risks"):
        console.print("\n[bold red]Triggered Macro/Policy Risk Transmission:[/bold red]")
        for r in risks:
            console.print(f"  • [{r['severity']}] {r['risk_code']}: {r['metric_breach']} ({r['policy_driver']})")


def run_stock_cli(
    query: str,
    *,
    verify: bool = False,
    force: bool = False,
    as_json: bool = False,
    data_dir: Path | None = None,
    outputs_dir: Path | None = None,
) -> int:
    paths = ensure_dirs()
    d_dir = data_dir or paths.data_dir
    o_dir = outputs_dir or paths.outputs_dir

    if verify:
        with _default_sessionmaker()() as s:
            dossier, _ = verify_single_stock(
                s, query, data_dir=d_dir, outputs_dir=o_dir, force_refresh=force
            )
    else:
        latest = d_dir / "snapshots" / "latest.json"
        if latest.is_file():
            bundle = load_bundle_from_file(latest)
            dossier = diagnose_single_stock(bundle, query)
        else:
            with _default_sessionmaker()() as s:
                from indian_portfolio_agent.portfolio.snapshot_store import build_bundle_from_local_state
                bundle = build_bundle_from_local_state(s, data_dir=d_dir, outputs_dir=o_dir)
                dossier = diagnose_single_stock(bundle, query)

    if dossier is None:
        console.print(f"[red]Unknown stock / ISIN:[/red] {query}")
        return 1

    if as_json:
        print(json.dumps(dossier, indent=2))
    else:
        render_stock_report(dossier)
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="End-to-end single-stock Quant+Qual diagnostic")
    parser.add_argument("--stock", "--isin", required=True, dest="stock", help="ISIN, NSE symbol, or company name")
    parser.add_argument("--verify", action="store_true", help="Run live qualitative LangGraph verification before reporting")
    parser.add_argument("--force", action="store_true", help="Force refresh cached qualitative verification")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Print structured JSON dossier")
    args = parser.parse_args()
    raise SystemExit(run_stock_cli(args.stock, verify=args.verify, force=args.force, as_json=args.as_json))


if __name__ == "__main__":
    main()
