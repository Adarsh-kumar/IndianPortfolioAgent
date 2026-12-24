"""
Build the policy corpus: discover documents, then download them.

    python -m indian_portfolio_agent.cli.acquire discover [--source S ...] [--from-year 2010]
    python -m indian_portfolio_agent.cli.acquire download [--source S] [--limit N] [--retry-failed]
    python -m indian_portfolio_agent.cli.acquire status
    python -m indian_portfolio_agent.cli.acquire export-manual [--source S]
    python -m indian_portfolio_agent.cli.acquire register-manual [--source S]

Some hosts (RBI's PDF host) run bot-defense that scripts must not bypass. Those documents are
"manual": `export-manual` writes a CSV of URLs and the exact path each file should be saved to;
download them in a browser, then `register-manual` validates and records what you saved.

Discovery only reads listing pages. Downloads go to policy_docs/archive/<source>/<period>/
and are recorded in data/corpus/manifest.db. Both steps are safe to re-run.
"""
from __future__ import annotations

import argparse
import csv
import logging
import re
from collections import Counter
from pathlib import Path
from urllib.parse import unquote, urlparse

from rich.console import Console
from rich.table import Table

from indian_portfolio_agent.acquire.http import (
    BlockedError,
    FetchError,
    HostGivenUp,
    PoliteClient,
    RobotsDisallowed,
)
from indian_portfolio_agent.acquire.manifest import Manifest
from indian_portfolio_agent.acquire.sources import SOURCES
from indian_portfolio_agent.store.paths import get_paths

console = Console()


def manifest_path() -> Path:
    return get_paths().data_dir / "corpus" / "manifest.db"


def archive_root() -> Path:
    return get_paths().policy_docs_dir / "archive"


def local_path_for(source: str, period: str, url: str, content_type: str = "pdf", doc_id: str = "") -> Path:
    """<archive>/<source>/<period>/<parent>__<file>: stable, readable, unique in practice.

    HTML pages (e.g. RBI press releases) all share one URL path and differ only by query string,
    so they are named by document id instead.
    """
    if content_type == "html":
        return archive_root() / source / period / f"{doc_id}.html"
    parts = [unquote(p) for p in urlparse(url).path.split("/") if p]
    name = "__".join(parts[-2:]) if len(parts) > 1 else parts[-1]
    name = re.sub(r"[^\w.\-]+", "_", name)
    return archive_root() / source / period / name


def cmd_discover(args: argparse.Namespace) -> None:
    client, manifest = PoliteClient(min_delay=args.delay), Manifest(manifest_path())
    for name in args.source or SOURCES:
        fn, default_from = SOURCES[name]
        start = args.from_year or default_from
        console.print(f"[bold]Discovering {name}[/bold] from fiscal year {start}...")
        try:
            refs = list(fn(client, start, args.to_year or 9999, known=manifest.known_landing_urls()))
        except FetchError as exc:
            console.print(f"[red]  {name}: {exc}[/red]")
            continue
        new, known = manifest.add_discovered(refs)
        console.print(f"  {len(refs)} documents ({new} new, {known} already known)")
        per_year = Counter(r.fiscal_year for r in refs)
        console.print("  per fiscal year: " + ", ".join(f"{y}:{n}" for y, n in sorted(per_year.items())))
        undated = sum(1 for r in refs if r.published_date is None)
        if undated:
            console.print(f"  [yellow]{undated} documents have no release date (excluded from backtests)[/yellow]")


def cmd_download(args: argparse.Namespace) -> None:
    client, manifest = PoliteClient(min_delay=args.delay), Manifest(manifest_path())
    tiers = ("core", "detail") if args.tier == "all" else ("core",)
    rows = manifest.pending(source=args.source, limit=args.limit, retry_failed=args.retry_failed, tiers=tiers)
    console.print(f"{len(rows)} document(s) to download")
    ok = failed = 0
    for i, row in enumerate(rows, 1):
        dest = local_path_for(row["source"], row["period_label"], row["url"], row["content_type"], row["id"])
        try:
            sha, size = client.download(row["url"], dest, row["content_type"])
        except HostGivenUp as exc:
            console.print(f"[red]Stopping: {exc}[/red]")
            break
        except (BlockedError, RobotsDisallowed) as exc:
            manifest.mark_failed(row["id"], str(exc), blocked=True)
            failed += 1
            console.print(f"[yellow][{i}/{len(rows)}] blocked: {row['url']} ({exc})[/yellow]")
            continue
        except FetchError as exc:
            manifest.mark_failed(row["id"], str(exc))
            failed += 1
            console.print(f"[red][{i}/{len(rows)}] failed: {row['url']} ({exc})[/red]")
            continue
        manifest.mark_downloaded(row["id"], local_path=str(dest), sha256=sha, size=size)
        ok += 1
        console.print(f"[green][{i}/{len(rows)}] ok[/green] {dest.name} ({size / 1e6:.1f} MB)")
    console.print(f"\nDone: {ok} downloaded, {failed} failed/blocked.")


def _manual_dest(row) -> Path:
    return local_path_for(row["source"], row["period_label"], row["url"], row["content_type"], row["id"])


def cmd_export_manual(args: argparse.Namespace) -> None:
    manifest = Manifest(manifest_path())
    tiers = ("core", "detail") if args.tier == "all" else ("core",)
    rows = manifest.manual_documents(source=args.source, tiers=tiers)
    out = manifest_path().parent / "manual_downloads.csv"
    with out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["source", "period", "tier", "published_date", "title", "url", "save_as"])
        for r in rows:
            w.writerow([r["source"], r["period_label"], r["tier"], r["published_date"], r["title"], r["url"], _manual_dest(r)])
    core = sum(1 for r in rows if r["tier"] == "core")
    console.print(f"Wrote {len(rows)} documents to {out}" + ("" if args.tier == "all" else " (core only; --tier all for chapters)"))
    console.print("Download each URL in a browser, save it at the `save_as` path, then run `register-manual`.")


def cmd_register_manual(args: argparse.Namespace) -> None:
    import hashlib

    manifest = Manifest(manifest_path())
    ok = missing = bad = 0
    for r in manifest.manual_documents(source=args.source):
        dest = _manual_dest(r)
        if not dest.exists():
            missing += 1
            continue
        data = dest.read_bytes()
        if r["content_type"] == "pdf" and not data.startswith(b"%PDF-"):
            console.print(f"[red]not a PDF, ignored: {dest}[/red]")
            bad += 1
            continue
        manifest.mark_downloaded(r["id"], local_path=str(dest), sha256=hashlib.sha256(data).hexdigest(), size=len(data))
        ok += 1
    console.print(f"Registered {ok}; {missing} not downloaded yet; {bad} rejected.")


def cmd_status(_: argparse.Namespace) -> None:
    manifest = Manifest(manifest_path())
    table = Table(title="Corpus manifest")
    for col in ("source", "status", "documents", "size (MB)", "undated"):
        table.add_column(col)
    for r in manifest.stats():
        table.add_row(r["source"], r["status"], str(r["n"]), f"{r['bytes'] / 1e6:.0f}", str(r["undated"]))
    console.print(table)
    cov = Table(title="Coverage by fiscal year")
    for col in ("source", "FY", "documents", "downloaded", "released"):
        cov.add_column(col)
    for r in manifest.coverage():
        cov.add_row(r["source"], str(r["fiscal_year"]), str(r["n"]), str(r["downloaded"]), r["published"] or "[yellow]unknown[/yellow]")
    console.print(cov)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--delay", type=float, default=1.5, help="seconds between requests to one host")
    sub = parser.add_subparsers(dest="command", required=True)
    d = sub.add_parser("discover")
    d.add_argument("--source", nargs="+", choices=list(SOURCES))
    d.add_argument("--from-year", type=int, help="earliest fiscal-year start (default per source)")
    d.add_argument("--to-year", type=int, help="latest fiscal-year start (default: all)")
    d.set_defaults(fn=cmd_discover)
    dl = sub.add_parser("download")
    dl.add_argument("--source", choices=list(SOURCES))
    dl.add_argument("--limit", type=int, help="download at most N documents")
    dl.add_argument("--retry-failed", action="store_true")
    dl.add_argument("--tier", choices=["core", "all"], default="core",
                    help="core = narrative/summary documents (default); all adds bulk per-ministry/notification files")
    dl.set_defaults(fn=cmd_download)
    sub.add_parser("status").set_defaults(fn=cmd_status)
    for name, fn in (("export-manual", cmd_export_manual), ("register-manual", cmd_register_manual)):
        m = sub.add_parser(name)
        m.add_argument("--source", choices=list(SOURCES))
        if name == "export-manual":
            m.add_argument("--tier", choices=["core", "all"], default="core")
        m.set_defaults(fn=fn)
    parser.add_argument("-v", "--verbose", action="store_true", help="log every page fetched")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING, format="%(message)s")
    args.fn(args)


if __name__ == "__main__":
    main()
