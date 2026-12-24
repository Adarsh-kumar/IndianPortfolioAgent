"""
CLI entry point for running investability analysis.

Usage:
    python -m indian_portfolio_agent.cli.analyse --sector "Healthcare"
    python -m indian_portfolio_agent.cli.analyse --sector "Healthcare" "Infrastructure" "Agriculture"
    python -m indian_portfolio_agent.cli.analyse --all
"""
from __future__ import annotations

import argparse
import asyncio
import json

from rich.console import Console
from rich.table import Table

from indian_portfolio_agent.store import ensure_dirs
from indian_portfolio_agent.store.sector_map import all_canonical_sectors

console = Console()


def main():
    parser = argparse.ArgumentParser(
        description="Run investability analysis for Indian sectors"
    )
    # Not required=True: --list is a standalone action and must not demand a
    # sector selection alongside it.
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--sector", nargs="+",
        help="One or more canonical sector names to analyse",
    )
    group.add_argument(
        "--all", action="store_true", dest="all_sectors",
        help="Analyse all canonical sectors",
    )
    parser.add_argument(
        "--list", action="store_true", dest="list_sectors",
        help="List all available canonical sectors and exit",
    )
    parser.add_argument(
        "--verbose", "-v", action="store_true",
        help="Dump full dossier context, prompts, and raw LLM response",
    )

    args = parser.parse_args()

    if args.list_sectors:
        sectors = all_canonical_sectors()
        console.print(f"\n[bold]{len(sectors)} canonical sectors:[/bold]")
        for s in sectors:
            console.print(f"  {s}")
        return

    if args.all_sectors:
        sectors = all_canonical_sectors()
    elif args.sector:
        sectors = args.sector
    else:
        parser.error("one of the arguments --sector --all --list is required")

    # Set verbose flag before importing graph nodes
    if args.verbose:
        from indian_portfolio_agent.graph import nodes as _nodes_mod
        _nodes_mod.VERBOSE = True
        console.print("[dim]Verbose mode ON — will dump full context & prompts[/dim]")

    console.print(f"\n[bold green]Investability Analysis — {len(sectors)} sector(s)[/bold green]")
    for s in sectors:
        console.print(f"  • {s}")

    # Run the graph
    from indian_portfolio_agent.graph.workflow import run_research

    result = asyncio.run(run_research(sector_universe=sectors))

    # Display results
    dives = result.get("sector_deep_dives", {})
    if not dives:
        console.print("\n[yellow]No analysis results produced.[/yellow]")
        if result.get("warnings"):
            for w in result["warnings"]:
                console.print(f"  [yellow]⚠ {w}[/yellow]")
        return

    # Summary table
    table = Table(title="Sector Investability Summary")
    table.add_column("Sector", style="cyan", min_width=20)
    table.add_column("Rating", style="bold")
    table.add_column("Confidence", style="magenta")
    table.add_column("Horizon", style="green")
    table.add_column("Stage", style="cyan")
    table.add_column("Macro Axes", style="yellow")
    table.add_column("Max pos %", justify="right")
    table.add_column("Tailwinds", style="dim", max_width=40)
    table.add_column("Headwinds", style="dim", max_width=40)

    rating_colors = {
        "STRONG_BUY": "bold green",
        "BUY": "green",
        "HOLD": "yellow",
        "CAUTIOUS": "red",
        "AVOID": "bold red",
    }

    for sector, dive in sorted(dives.items()):
        rating = dive.get("rating", "?")
        color = rating_colors.get(rating, "white")
        table.add_row(
            sector,
            f"[{color}]{rating}[/{color}]",
            dive.get("confidence", "?"),
            dive.get("time_horizon", "?"),
            f'{dive.get("evidence_stage", "?")} {dive.get("stage_name", "")}'.strip(),
            f'{dive.get("axis_regime", "?")} ({dive.get("net_macro_score", "?")})'
            if "axis_regime" in dive else "?",
            str(dive.get("max_position_pct", "?")),
            "; ".join(dive.get("tailwinds", [])[:2]),
            "; ".join(dive.get("headwinds", [])[:2]),
        )

    console.print()
    console.print(table)

    # Detailed output for each sector
    for sector, dive in sorted(dives.items()):
        console.print(f"\n{'='*60}")
        console.print(f"[bold cyan]{sector}[/bold cyan]")
        console.print(f"{'='*60}")
        console.print(f"[bold]Rating:[/bold] {dive.get('rating', '?')} ({dive.get('confidence', '?')} confidence)")
        console.print(f"[bold]Horizon:[/bold] {dive.get('time_horizon', '?')}")
        console.print(
            f"[bold]Evidence stage:[/bold] {dive.get('evidence_stage', '?')} "
            f"({dive.get('stage_name', '?')}), execution score {dive.get('execution_score', '?')}/100, "
            f"max single position {dive.get('max_position_pct', '?')}%"
        )
        for note in dive.get('stage_notes', []):
            console.print(f"  [dim]note: {note}[/dim]")
        if "macro_axes" in dive:
            axes_str = ", ".join(
                f"{k}={v.get('score', 0):+d}"
                for k, v in dive["macro_axes"].items()
            )
            console.print(
                f"[bold]Macro axes:[/bold] {dive.get('axis_regime', '?')} "
                f"(net {dive.get('net_macro_score', '?')}/100, multiplier {dive.get('axis_cap_multiplier', '?')}x; "
                f"{axes_str})"
            )
            for note in dive.get("axis_notes", []):
                console.print(f"  [dim]axis note: {note}[/dim]")
        console.print(f"\n[bold]Policy Trajectory:[/bold]\n  {dive.get('policy_trajectory', 'N/A')}")
        console.print(f"\n[bold]Rationale:[/bold]\n  {dive.get('rationale', 'N/A')}")

        tw = dive.get("tailwinds", [])
        if tw:
            console.print(f"\n[bold green]Tailwinds:[/bold green]")
            for t in tw:
                console.print(f"  ✓ {t}")

        hw = dive.get("headwinds", [])
        if hw:
            console.print(f"\n[bold red]Headwinds:[/bold red]")
            for h in hw:
                console.print(f"  ✗ {h}")

        risks = dive.get("key_risks", [])
        if risks:
            console.print(f"\n[bold yellow]Key Risks:[/bold yellow]")
            for r in risks:
                console.print(f"  ⚠ {r}")

        gaps = dive.get("data_gaps", [])
        if gaps:
            console.print(f"\n[bold magenta]Data Gaps:[/bold magenta]")
            for g in gaps:
                console.print(f"  ? {g}")

        # Web citations for this sector
        web_cites = dive.get("web_citations", [])
        if web_cites:
            console.print(f"\n[bold blue]Web Sources ({len(web_cites)}):[/bold blue]")
            for c in web_cites[:8]:
                title = c.get("title", c.get("url", ""))
                url = c.get("url", "")
                console.print(f"  → {title}")
                if url and url != title:
                    console.print(f"    [dim]{url}[/dim]")

    # Report path
    report_path = result.get("report_artifacts", {}).get("json_path")
    if report_path:
        console.print(f"\n[dim]Full report saved: {report_path}[/dim]")

    # Warnings
    warnings = result.get("warnings", [])
    if warnings:
        console.print(f"\n[yellow]Warnings ({len(warnings)}):[/yellow]")
        for w in warnings:
            console.print(f"  ⚠ {w}")


if __name__ == "__main__":
    main()
