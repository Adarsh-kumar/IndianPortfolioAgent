"""
CLI runner to fetch recent PIB/RBI/SEBI policy releases, compile them into
verifiable ``PolicyClaim`` records, and merge into ``data/policy_claims.yaml``.

Usage:
    python -m indian_portfolio_agent.cli.sync_policy_claims [--sources pib rbi sebi] [--limit 8] [--dry-run] [--republish]
"""
from __future__ import annotations

import argparse
from collections.abc import Callable
from pathlib import Path

from rich.console import Console
from rich.table import Table

from indian_portfolio_agent.acquire.sources.policy_releases import (
    PolicyReleaseDoc,
    fetch_recent_policy_releases,
)
from indian_portfolio_agent.analysis.policy_claims import PolicyClaim, load_policy_claims
from indian_portfolio_agent.cli.publish_snapshot import run_publish_pipeline
from indian_portfolio_agent.config import get_settings
from indian_portfolio_agent.retrieve.policy_compiler import (
    ChatFn,
    compile_release_to_claims,
    merge_and_save_policy_claims,
)
from indian_portfolio_agent.store.paths import ensure_dirs

console = Console()

FetchFn = Callable[[tuple[str, ...], int], list[PolicyReleaseDoc]]


def run_sync_policy_claims(
    *,
    data_dir: Path,
    outputs_dir: Path | None = None,
    sources: tuple[str, ...] = ("pib", "rbi", "sebi"),
    limit: int = 8,
    model: str = "",
    dry_run: bool = False,
    republish: bool = False,
    fetch_fn: FetchFn | None = None,
    chat_fn: ChatFn | None = None,
) -> int:
    """Fetch unseen policy releases, compile typed claims, and merge into YAML."""
    claims_path = data_dir / "policy_claims.yaml"
    existing_claims = load_policy_claims(claims_path)
    seen_doc_ids = {c.doc_id for c in existing_claims}

    docs = (
        fetch_fn(sources, limit)
        if fetch_fn is not None
        else fetch_recent_policy_releases(sources=sources, limit_per_source=limit)
    )
    unseen_docs = [doc for doc in docs if doc.doc_id not in seen_doc_ids]
    skipped = len(docs) - len(unseen_docs)

    console.print(
        f"[cyan]Fetched {len(docs)} policy releases[/cyan] "
        f"({skipped} already compiled, {len(unseen_docs)} unseen)."
    )

    resolved_model = model or get_settings().openrouter_model
    compiled: list[PolicyClaim] = []
    for doc in unseen_docs:
        extracted = compile_release_to_claims(
            doc,
            chat_fn=chat_fn,
            model=resolved_model,
        )
        compiled.extend(extracted)

    if compiled:
        table = Table(title=f"Compiled Policy Claims ({len(compiled)})")
        table.add_column("Claim ID", style="cyan")
        table.add_column("Source")
        table.add_column("Date")
        table.add_column("Sector")
        table.add_column("Role")
        table.add_column("Mechanism")
        table.add_column("Stage", justify="right")
        table.add_column("Direction")
        for c in compiled:
            dir_style = (
                "green" if c.direction == "tailwind" else "red" if c.direction == "headwind" else "yellow"
            )
            table.add_row(
                c.claim_id,
                c.source_type,
                c.published_date,
                c.sector,
                c.value_chain_role,
                c.mechanism,
                str(c.commitment_stage),
                f"[{dir_style}]{c.direction}[/{dir_style}]",
            )
        console.print(table)
    else:
        console.print("[yellow]No new equity-relevant claims extracted from unseen releases.[/yellow]")

    if dry_run:
        console.print("[yellow]Dry-run mode: policy_claims.yaml was not modified.[/yellow]")
        return 0

    if compiled:
        summary = merge_and_save_policy_claims(compiled, claims_path)
        console.print(
            f"[bold green]Saved {summary.dest_path}:[/bold green] "
            f"+{summary.added_count} added, {summary.updated_count} updated, "
            f"{summary.total_claims} total claims."
        )

    if republish:
        resolved_outputs = outputs_dir or (data_dir.parent / "outputs")
        return run_publish_pipeline(data_dir=data_dir, outputs_dir=resolved_outputs)

    return 0


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Sync dated PIB/RBI/SEBI releases into verified policy_claims.yaml"
    )
    parser.add_argument(
        "--sources",
        nargs="+",
        choices=("pib", "rbi", "sebi"),
        default=["pib", "rbi", "sebi"],
        help="Official release feeds to fetch",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=8,
        help="Max releases to fetch per source",
    )
    parser.add_argument(
        "--model",
        default="",
        help="Override OpenRouter model for claim compilation",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Fetch and compile claims without modifying policy_claims.yaml or republishing",
    )
    parser.add_argument(
        "--republish",
        action="store_true",
        help="Rebuild and publish data/snapshots/latest.json after saving claims",
    )
    args = parser.parse_args()

    paths = ensure_dirs()
    code = run_sync_policy_claims(
        data_dir=paths.data_dir,
        outputs_dir=paths.outputs_dir,
        sources=tuple(args.sources),
        limit=max(1, args.limit),
        model=args.model,
        dry_run=args.dry_run,
        republish=args.republish,
    )
    raise SystemExit(code)


if __name__ == "__main__":
    main()
