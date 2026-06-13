from __future__ import annotations

import asyncio

from rich.console import Console

from indian_portfolio_agent.graph import run_research


async def _main() -> None:
    console = Console()
    console.print("[bold]IndianPortfolioAgent demo run[/]")

    final_state = await run_research(
        sector_universe=["PHARMA"],
        risk_band="medium",
        time_horizon="1-3y",
        constraints={"max_sector_weight": 0.3},
    )

    console.print("\n[bold]Done.[/]")
    console.print(f"- Run ID: [cyan]{final_state['run_id']}[/]")
    console.print(f"- Documents: [cyan]{len(final_state.get('documents', []))}[/]")
    console.print(f"- Chunks: [cyan]{len(final_state.get('chunks', []))}[/]")
    console.print(f"- Report: [cyan]{final_state.get('report_artifacts', {}).get('json_path')}[/]")


def main() -> None:
    asyncio.run(_main())


if __name__ == "__main__":
    main()

