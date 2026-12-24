"""
CLI to sync optional macro/master/company CSVs, run the QA diff gate, and
atomically publish ``data/snapshots/latest.json`` for the stateless B2B API.

Usage:
    python -m indian_portfolio_agent.cli.publish_snapshot [--sync-fred] [--dry-run]
"""
from __future__ import annotations

import argparse
from pathlib import Path

from rich.console import Console
from rich.table import Table
from sqlalchemy import select

from indian_portfolio_agent.acquire.sources.pilot_equity_feed import (
    fetch_batch_yfinance_metrics,
    fetch_nifty500_csv_bytes,
)
from indian_portfolio_agent.db.models import MacroIndicator
from indian_portfolio_agent.db.session import _default_sessionmaker
from indian_portfolio_agent.portfolio import pms_service
from indian_portfolio_agent.portfolio.sectors import load_security_master
from indian_portfolio_agent.portfolio.security_master_builder import (
    build_security_master_from_nifty500,
    write_security_master_csv,
)
from indian_portfolio_agent.portfolio.snapshot_publisher import (
    SnapshotGateError,
    diff_snapshot_bundles,
    publish_snapshot_bundle,
)
from indian_portfolio_agent.portfolio.snapshot_store import (
    build_bundle_from_local_state,
    load_bundle_from_file,
)
from indian_portfolio_agent.retrieve.india_quant_sync import (
    sync_cga_capex_to_db,
    sync_dgtr_remedies_to_store,
    sync_mospi_iip_to_yaml,
    sync_nsdl_fpi_to_db,
    sync_rbi_sectoral_credit_to_db,
)
from indian_portfolio_agent.retrieve.providers import resolve_company_scorecards
from indian_portfolio_agent.retrieve.macro_sync import (
    audit_macro_freshness,
    sync_fred_macro_to_db,
    sync_global_macro_releases_to_db,
    sync_india_macro_to_db,
)
from indian_portfolio_agent.store.paths import ensure_dirs

console = Console()


def run_publish_pipeline(
    *,
    data_dir: Path,
    outputs_dir: Path,
    sync_fred: bool = False,
    sync_india_macro: bool = False,
    sync_nsdl_fpi: bool = False,
    sync_mospi_iip: bool = False,
    sync_rbi_credit: bool = False,
    sync_cga_capex: bool = False,
    sync_global_macro: bool = False,
    sync_dgtr: bool = False,
    sync_qualitative_isins: list[str] | None = None,
    fetch_nifty500: bool = False,
    sync_pilot_yfinance: bool = False,
    nifty500_csv: Path | None = None,
    metrics_csv: Path | None = None,
    quarantine: list[str] | None = None,
    min_coverage_pct: float = 0.0,
    max_stage_jumps: int = 25,
    max_stale_macro: int | None = None,
    include_research_cache: bool = True,
    dry_run: bool = False,
    force: bool = False,
    session_factory=None,
) -> int:
    """Execute ingestion steps, run QA diff, and optionally publish snapshot."""
    master_path = data_dir / "security_master.csv"
    nifty_bytes: bytes | None = None
    if nifty500_csv is not None:
        nifty_bytes = nifty500_csv.read_bytes()
    elif fetch_nifty500:
        nifty_bytes = fetch_nifty500_csv_bytes()

    if nifty_bytes is not None:
        existing = load_security_master(master_path)
        built = build_security_master_from_nifty500(
            nifty_bytes, existing_master=existing, preserve_existing=True
        )
        write_security_master_csv(built.rows, master_path)
        console.print(
            f"[green]Updated security_master.csv:[/green] {built.mapped_count}/{built.total_rows} mapped "
            f"({built.preserved_overrides} preserved)."
        )

    maker = session_factory or _default_sessionmaker()
    with maker() as session:
        if sync_fred:
            sync_res = sync_fred_macro_to_db(session)
            console.print(
                f"[green]Synced FRED macro indicators:[/green] {sync_res.upserted_count} observations "
                f"({', '.join(sync_res.series_ids)})."
            )
        if sync_india_macro:
            in_res = sync_india_macro_to_db(session)
            console.print(
                f"[green]Synced India official macro indicators:[/green] {in_res.upserted_count} observations "
                f"({', '.join(in_res.series_ids)})."
            )
        if sync_nsdl_fpi:
            nsdl_res = sync_nsdl_fpi_to_db(session, data_dir=data_dir)
            console.print(
                f"[green]Synced NSDL FPI flows:[/green] as_of={nsdl_res.as_of_date}, "
                f"{nsdl_res.sector_buckets_updated} sectors, {nsdl_res.macro_upserted} macro row(s)."
            )
        if sync_mospi_iip:
            iip_res = sync_mospi_iip_to_yaml(data_dir=data_dir)
            console.print(
                f"[green]Synced MoSPI IIP output:[/green] as_of={iip_res.as_of_date}, "
                f"{iip_res.sector_buckets_updated} series."
            )
        if sync_rbi_credit:
            rbi_res = sync_rbi_sectoral_credit_to_db(session, data_dir=data_dir)
            console.print(
                f"[green]Synced RBI sectoral credit:[/green] as_of={rbi_res.as_of_date}, "
                f"{rbi_res.sector_buckets_updated} sectors, {rbi_res.macro_upserted} macro row(s)."
            )
        if sync_cga_capex:
            cga_res = sync_cga_capex_to_db(session, data_dir=data_dir)
            console.print(
                f"[green]Synced CGA Union Capex:[/green] as_of={cga_res.as_of_date}, "
                f"{cga_res.sector_buckets_updated} ministries, {cga_res.macro_upserted} macro row(s)."
            )
        if sync_global_macro:
            glob_res = sync_global_macro_releases_to_db(session)
            console.print(
                f"[green]Synced global macro releases:[/green] {glob_res.upserted_count} observations "
                f"({', '.join(glob_res.series_ids)})."
            )
        if sync_dgtr:
            dgtr_res = sync_dgtr_remedies_to_store(data_dir=data_dir)
            console.print(
                f"[green]Synced DGTR trade remedies:[/green] as_of={dgtr_res.as_of_date}, "
                f"{dgtr_res.sector_buckets_updated} sector(s), {dgtr_res.macro_upserted} claim change(s)."
            )
        if metrics_csv is not None:
            imp = pms_service.import_company_metrics(session, metrics_csv.read_bytes(), metrics_csv.name)
            console.print(f"[green]Imported company metrics:[/green] {imp.imported_count} rows.")
        if sync_pilot_yfinance:
            fx_row = session.scalar(
                select(MacroIndicator)
                .where(MacroIndicator.series_id == "usd_inr")
                .order_by(MacroIndicator.obs_date.desc(), MacroIndicator.id.desc())
            )
            usd_inr_val = float(fx_row.value) if fx_row is not None else None
            master_entries = [
                {"isin": k, **v} for k, v in load_security_master(master_path).items() if v.get("symbol")
            ]
            yf_rows, failed = fetch_batch_yfinance_metrics(master_entries, usd_inr=usd_inr_val)
            imp_yf = pms_service.import_company_metric_rows(session, yf_rows, source="yfinance_pilot")
            console.print(
                f"[green]Synced pilot NSE financials (yfinance):[/green] {imp_yf.imported_count} imported, "
                f"{len(failed)} skipped/failed."
            )
        if sync_qualitative_isins:
            master_dict = load_security_master(master_path)
            targets = [
                (
                    isin.strip().upper(),
                    master_dict.get(isin.strip().upper(), {}).get("name", isin.strip().upper()),
                    master_dict.get(isin.strip().upper(), {}).get("canonical_sector", "Unmapped"),
                )
                for isin in sync_qualitative_isins
                if isin.strip()
            ]
            if targets:
                enriched = resolve_company_scorecards(
                    session, targets, allow_web=True, force_refresh=force
                )
                session.commit()
                console.print(f"[green]Enriched qualitative checks:[/green] {len(enriched)} company record(s).")

        freshness = audit_macro_freshness(session)
        candidate = build_bundle_from_local_state(
            session,
            data_dir=data_dir,
            outputs_dir=outputs_dir,
            include_research_cache=include_research_cache,
            quarantined_isins=quarantine or (),
        )

    snapshots_dir = data_dir / "snapshots"
    latest_path = snapshots_dir / "latest.json"
    previous = load_bundle_from_file(latest_path) if latest_path.is_file() else None

    diff = diff_snapshot_bundles(
        candidate,
        previous,
        macro_freshness=freshness,
        min_coverage_pct=min_coverage_pct,
        max_unexplained_stage_jumps=max_stage_jumps,
        max_stale_macro_count=max_stale_macro,
    )

    table = Table(title=f"Snapshot QA Diff ({diff.candidate_version})")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", justify="right")
    table.add_row("Scored Companies", f"{diff.candidate_companies} (prev {diff.previous_companies})")
    table.add_row("Master Coverage %", f"{diff.coverage_vs_master_pct:.1f}%")
    table.add_row("Added / Removed ISINs", f"+{len(diff.added_isins)} / -{len(diff.removed_isins)}")
    table.add_row("Stage Distribution (0-4)", " / ".join(str(diff.stage_counts[i]) for i in range(5)))
    table.add_row("Enrichment Tiers", str(diff.enrichment_tier_counts))
    table.add_row("Data Mix (mixed/indexed)", str(diff.data_mix_counts))
    table.add_row("Stage Shifts (>=2 unexplained)", f"{len(diff.stage_shifts)} ({diff.large_stage_jumps_without_new_date})")
    table.add_row("New Value-Trap Flags", str(len(diff.new_value_traps)))
    table.add_row(
        "Macro Indicators (fresh/stale/missing)",
        f"{diff.macro_fresh_count} / {diff.macro_stale_count} / {diff.macro_missing_count}",
    )
    table.add_row("QA Gate Status", "[green]PASS[/green]" if diff.passed else "[red]FAIL[/red]")
    console.print(table)

    for reason in diff.gate_failures:
        console.print(f"[red]GATE FAILURE:[/red] {reason}")

    if dry_run:
        console.print("[yellow]Dry-run mode: no snapshot files written.[/yellow]")
        return 0 if diff.passed else 1

    try:
        out = publish_snapshot_bundle(candidate, snapshots_dir=snapshots_dir, diff=diff, force=force)
    except SnapshotGateError:
        console.print("[red]Aborted publish due to QA gate failure (pass --force to override).[/red]")
        return 2

    console.print(f"[bold green]Published snapshot:[/bold green] {out.latest_path}")
    console.print(f"[dim]Archive: {out.archive_path} | QA Report: {out.qa_report_path}[/dim]")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate & publish immutable diagnostic snapshot bundle")
    parser.add_argument("--sync-fred", action="store_true", help="Fetch public FRED macro series before publish")
    parser.add_argument("--sync-india-macro", action="store_true", help="Fetch official RBI rates & MoSPI CPI before publish")
    parser.add_argument("--sync-nsdl-fpi", action="store_true", help="Fetch NSDL fortnightly sector FPI flows before publish")
    parser.add_argument("--sync-mospi-iip", action="store_true", help="Fetch MoSPI 2-digit NIC monthly IIP output before publish")
    parser.add_argument("--sync-rbi-credit", action="store_true", help="Fetch RBI sectoral bank credit deployment before publish")
    parser.add_argument("--sync-cga-capex", action="store_true", help="Fetch CGA Union Capex YoY & ministry pace before publish")
    parser.add_argument("--sync-global-macro", action="store_true", help="Fetch China PPI, India/US Mfg PMI & NY Fed EFFR before publish")
    parser.add_argument("--sync-dgtr", action="store_true", help="Fetch official DGTR trade remedy notifications into policy claims")
    parser.add_argument("--sync-india-quant", action="store_true", help="Sync all official India quant sources (RBI, MoSPI, NSDL, CGA)")
    parser.add_argument("--sync-all-macro", action="store_true", help="Sync FRED, Global releases, and all India official quant feeds")
    parser.add_argument("--sync-qual-isins", nargs="*", default=[], help="ISINs for Plane A qualitative LangGraph enrichment before publish")
    parser.add_argument("--fetch-nifty500", action="store_true", help="Download official Nifty-500 constituent CSV")
    parser.add_argument("--sync-pilot-yfinance", action="store_true", help="Fetch .NS baseline financials via yfinance")
    parser.add_argument("--nifty500-csv", type=Path, default=None, help="Nifty 500 constituent CSV path")
    parser.add_argument("--metrics-csv", type=Path, default=None, help="Bulk company financials CSV path")
    parser.add_argument("--quarantine", nargs="*", default=[], help="ISINs to quarantine (kill switch)")
    parser.add_argument("--min-coverage-pct", type=float, default=0.0, help="Minimum security_master coverage %%")
    parser.add_argument("--max-stage-jumps", type=int, default=25, help="Max >=2 stage jumps without new date")
    parser.add_argument("--max-stale-macro", type=int, default=None, help="Max allowed stale macro series")
    parser.add_argument("--no-cache", action="store_true", help="Exclude ResearchCache; use indexed CompanyMetric only")
    parser.add_argument("--dry-run", action="store_true", help="Run QA diff without writing snapshot files")
    parser.add_argument("--force", action="store_true", help="Publish even if QA gates fail")
    args = parser.parse_args()

    paths = ensure_dirs()
    code = run_publish_pipeline(
        data_dir=paths.data_dir,
        outputs_dir=paths.outputs_dir,
        sync_fred=args.sync_fred or args.sync_all_macro,
        sync_india_macro=args.sync_india_macro or args.sync_india_quant or args.sync_all_macro,
        sync_nsdl_fpi=args.sync_nsdl_fpi or args.sync_india_quant or args.sync_all_macro,
        sync_mospi_iip=args.sync_mospi_iip or args.sync_india_quant or args.sync_all_macro,
        sync_rbi_credit=args.sync_rbi_credit or args.sync_india_quant or args.sync_all_macro,
        sync_cga_capex=args.sync_cga_capex or args.sync_india_quant or args.sync_all_macro,
        sync_global_macro=args.sync_global_macro or args.sync_all_macro,
        sync_dgtr=args.sync_dgtr or args.sync_all_macro,
        sync_qualitative_isins=args.sync_qual_isins or None,
        fetch_nifty500=args.fetch_nifty500,
        sync_pilot_yfinance=args.sync_pilot_yfinance,
        nifty500_csv=args.nifty500_csv,
        metrics_csv=args.metrics_csv,
        quarantine=args.quarantine,
        min_coverage_pct=args.min_coverage_pct,
        max_stage_jumps=args.max_stage_jumps,
        max_stale_macro=args.max_stale_macro,
        include_research_cache=not args.no_cache,
        dry_run=args.dry_run,
        force=args.force,
    )
    raise SystemExit(code)


if __name__ == "__main__":
    main()
