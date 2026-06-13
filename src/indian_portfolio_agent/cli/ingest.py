import re
import argparse
import requests
import urllib3
from pathlib import Path
from bs4 import BeautifulSoup
from rich.console import Console
from rich.table import Table

import chromadb
from indian_portfolio_agent.store.paths import ensure_dirs

# Disable SSL warnings for government sites
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
console = Console()

def download_niti_reports(max_pages=5, items_per_page=50):
    """
    Scrapes NITI Aayog website and downloads PDF reports to policy_docs/niti_aayog.
    """
    target_dir = Path("policy_docs/niti_aayog")
    target_dir.mkdir(parents=True, exist_ok=True)
    
    pages = [
        'https://niti.gov.in/reports-and-publication',
        'https://niti.gov.in/publications',
        'https://niti.gov.in/reports',
        'https://niti.gov.in/annual-reports',
    ]
    
    # Add paginated division reports
    for p in range(max_pages):
        pages.append(f"https://niti.gov.in/publications/division-reports?items_per_page={items_per_page}&page={p}")
    
    console.print(f"[yellow]Target directory: {target_dir.absolute()}[/yellow]")
    
    seen = set()
    download_urls = []
    
    for page in pages:
        console.print(f"Finding links on {page}...")
        try:
            r = requests.get(page, verify=False, timeout=15)
            if r.status_code != 200:
                continue
                
            soup = BeautifulSoup(r.text, 'html.parser')
            links = soup.find_all('a', href=re.compile(r'/sites/default/files/.*\.pdf'))
            
            for link in links:
                href = link['href'].strip()
                if not href.startswith('http'):
                    href = f"https://niti.gov.in{href}"
                
                if href not in seen:
                    seen.add(href)
                    download_urls.append(href)
        except Exception as e:
            console.print(f"[red]Error scraping {page}: {e}[/red]")

    # Specific baseline doc
    target_doc = "https://niti.gov.in/sites/default/files/2026-02/Scenarios-Towards-Viksit-Bharat-and-Net-Zero-Social-Implications-of-Energy-Transition.pdf"
    if target_doc not in seen:
        download_urls.append(target_doc)

    console.print(f"[green]Found {len(download_urls)} unique PDF reports. Starting downloads...[/green]")

    for url in download_urls:
        filename = url.split("/")[-1]
        local_path = target_dir / filename
        
        if local_path.exists():
            continue
            
        console.print(f"Downloading: {filename}...")
        try:
            r = requests.get(url, verify=False, timeout=30)
            if r.status_code == 200:
                local_path.write_bytes(r.content)
            else:
                console.print(f"[red]Failed to download {filename} (Status {r.status_code})[/red]")
        except Exception as e:
            console.print(f"[red]Error downloading {filename}: {e}[/red]")

    console.print("\n[bold green]Download process complete.[/bold green]")


def run_structured_extraction(target_pdf: str | None = None, force: bool = False):
    """
    Phase 2 Structured Extraction Pipeline with State Machine:
    PDF → Section Split → LLM Extract → Structured JSON → ChromaDB Index

    State machine per document::

        pending → splitting → extracting → done
                     │             │
                     ▼             ▼
                   failed        failed

    Args:
        target_pdf: Optional specific PDF filename to process.
        force: If True, resets state and re-processes from scratch.
    """
    import concurrent.futures
    import json as json_mod

    from indian_portfolio_agent.parse.section_splitter import split_into_sections
    from indian_portfolio_agent.parse.structured_extractor import (
        extract_batch,
        build_batches,
        build_embed_text,
        should_skip_section,
    )
    from indian_portfolio_agent.store.extraction_state import (
        DocStatus,
        ExtractionStateStore,
    )
    from indian_portfolio_agent.store.sector_map import canonical_sector

    console.print("[bold green]Starting Phase 2 Structured Extraction Pipeline...[/bold green]")
    paths = ensure_dirs()

    # --- state store & vector DB ---
    store = ExtractionStateStore(paths.state_dir)
    db_path = paths.data_dir / "vector_db"
    client = chromadb.PersistentClient(path=str(db_path))
    collection = client.get_or_create_collection(name="structured_records")

    # --- gather PDFs ---
    sources = [
        {"root": Path("policy_docs/economic_survey"), "source_tag": "economic_survey"},
        {"root": Path("policy_docs/niti_aayog"), "source_tag": "niti_aayog"},
    ]

    all_pdfs: list[dict] = []
    for s in sources:
        if s["root"].exists():
            for p in sorted(s["root"].iterdir()):
                if p.is_file() and p.suffix.lower() == ".pdf":
                    if target_pdf and p.name != target_pdf:
                        continue
                    m = re.search(r"20\d\d", p.stem)
                    year = int(m.group(0)) if m else 0
                    all_pdfs.append({"path": p, "year": year, "source": s["source_tag"]})

    console.print(f"[yellow]Found {len(all_pdfs)} PDFs total.[/yellow]")

    total_processed = 0
    all_records_to_index: list[dict] = []

    for doc in all_pdfs:
        doc_id = doc["path"].stem
        doc_type = doc["source"]
        json_file = paths.structured_dir / f"{doc_id}_structured.json"

        # ---- state check ----
        ds = store.get(doc_id)

        if force:
            store.reset(doc_id)
            ds = store.get(doc_id)
            console.print(f"  [yellow]Force-reset state for {doc_id}[/yellow]")

        if ds.is_done:
            # Already fully extracted — just ensure records are indexed
            console.print(f"  [dim]{doc_id}: state={ds.status.value} → skipping extraction[/dim]")
            if json_file.exists():
                try:
                    loaded = json_mod.loads(json_file.read_text())
                    if loaded:
                        test_id = loaded[0].get("record_id")
                        existing = collection.get(ids=[test_id])
                        if not existing or not existing["ids"]:
                            console.print(f"    [yellow]Re-indexing {len(loaded)} records (missing from DB)...[/yellow]")
                            all_records_to_index.extend(loaded)
                except Exception:
                    console.print(f"    [red]Failed to load cached JSON for {doc_id}.[/red]")
            continue

        # ---- pipeline ----
        console.print(f"\n[bold cyan]Processing: {doc['path'].name}  (state={ds.status.value})[/bold cyan]")

        try:
            raw_bytes = doc["path"].read_bytes()

            # STEP 1: Splitting
            store.mark_splitting(doc_id)
            sections = split_into_sections(raw_bytes, doc_type, doc_id, doc["year"])
            total_sec = len(sections)
            skipped = sum(1 for s in sections if should_skip_section(s))
            console.print(f"  Split into {total_sec} sections ({skipped} non-content will be skipped)")

            # STEP 2: Extraction -- transition state
            ds = store.mark_extracting(doc_id, total_sec)
            completed: set[int] = set(ds.completed_sections)

            # Load any records already persisted for this doc (resume case)
            doc_records: list[dict] = []
            if completed and json_file.exists():
                try:
                    doc_records = json_mod.loads(json_file.read_text())
                    console.print(f"  Resuming: {len(completed)}/{total_sec} sections already done, {len(doc_records)} records on disk")
                except Exception:
                    doc_records = []

            # Build work queue (skip already-done + non-content)
            content_sections: list[dict] = []
            for i, section in enumerate(sections):
                if i in completed:
                    continue
                if should_skip_section(section):
                    store.mark_section_done(doc_id, i)
                    completed.add(i)
                    continue
                content_sections.append(section)
                # Tag with original index for state tracking
                section["_idx"] = i

            if content_sections:
                # Group sections into ~16K batches -> far fewer LLM calls
                batches = build_batches(content_sections)
                n_workers = min(12, len(batches))
                console.print(
                    f"  [yellow]{len(content_sections)} content sections -> "
                    f"{len(batches)} batches ({n_workers} threads)...[/yellow]"
                )

                with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as executor:
                    future_to_batch = {}
                    for batch_idx, batch in enumerate(batches):
                        future = executor.submit(extract_batch, batch, doc_type)
                        future_to_batch[future] = (batch_idx, batch)

                    for future in concurrent.futures.as_completed(future_to_batch):
                        batch_idx, batch = future_to_batch[future]
                        headings = [s.get("heading", "")[:40] for s in batch]
                        try:
                            records = future.result()
                            doc_records.extend(records)
                            # Mark all sections in this batch as done
                            for sec in batch:
                                idx = sec.get("_idx", -1)
                                if idx >= 0:
                                    completed.add(idx)
                                    ds.completed_sections.append(idx)
                            console.print(
                                f"    [green]Batch {batch_idx + 1}/{len(batches)}[/green] "
                                f"({len(batch)} sections) -> {len(records)} records  "
                                f"[dim]{headings[0]}...[/dim]"
                            )
                            # Persist after each batch completes
                            store.save()
                            json_file.write_text(
                                json_mod.dumps(doc_records, indent=2), encoding="utf-8"
                            )
                        except Exception as e:
                            console.print(
                                f"    [red]Batch {batch_idx + 1}/{len(batches)} failed: {e}[/red]"
                            )

            console.print(f"  [green]Total records from {doc_id}: {len(doc_records)}[/green]")
            console.print(f"  [dim]Saved → {json_file}[/dim]")

            # STEP 3: Mark done
            store.mark_done(doc_id)
            all_records_to_index.extend(doc_records)
            total_processed += 1

        except Exception as e:
            store.mark_failed(doc_id, str(e))
            console.print(f"[red]Error processing {doc['path'].name}: {e}[/red]")
            import traceback
            traceback.print_exc()

    # --- Index to ChromaDB ---
    if not all_records_to_index:
        console.print("\n[yellow]No new records to index.[/yellow]")
    else:
        console.print(f"\n[bold yellow]Indexing {len(all_records_to_index)} records into ChromaDB...[/bold yellow]")
        ids, documents, metadatas = [], [], []
        for record in all_records_to_index:
            rid = record.get("record_id")
            if not rid:
                continue
            ids.append(rid)
            documents.append(build_embed_text(record))
            metadatas.append({
                "doc_id": record.get("doc_id", "unknown"),
                "doc_type": record.get("doc_type", "unknown"),
                "year": record.get("year") or 0,
                "sector": record.get("sector", "Unknown"),
                "canonical_sector": canonical_sector(record.get("sector", "Unknown")),
                "policy_area": record.get("policy_area", "General"),
                "full_record": json_mod.dumps(record),
            })
        batch_size = 500
        for i in range(0, len(ids), batch_size):
            end = min(i + batch_size, len(ids))
            collection.add(ids=ids[i:end], documents=documents[i:end], metadatas=metadatas[i:end])

    console.print("\n[bold green]Structured Extraction Complete![/bold green]")
    table = Table(title="Extraction Results")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="magenta")
    table.add_row("PDFs Processed", str(total_processed))
    table.add_row("Records in ChromaDB", str(collection.count()))
    console.print(table)


def run_reindex():
    """
    Drop all ChromaDB collections and re-index from structured JSONs.

    Uses the updated build_embed_text (policy_area + proposal + context)
    and adds canonical_sector metadata for exact-match retrieval.
    """
    import json as json_mod
    import glob

    from indian_portfolio_agent.parse.structured_extractor import build_embed_text
    from indian_portfolio_agent.store.sector_map import canonical_sector

    paths = ensure_dirs()
    db_path = paths.data_dir / "vector_db"

    # --- 1. Nuke old DB entirely  ---
    import shutil
    if db_path.exists():
        shutil.rmtree(db_path)
        console.print(f"[yellow]Deleted old vector DB at {db_path}[/yellow]")
    db_path.mkdir(parents=True, exist_ok=True)

    client = chromadb.PersistentClient(path=str(db_path))
    collection = client.get_or_create_collection(name="structured_records")

    # --- 2. Load all structured JSONs ---
    json_files = sorted(glob.glob(str(paths.structured_dir / "echapter_*_structured.json")))
    if not json_files:
        console.print("[red]No structured JSON files found in data/structured/[/red]")
        return

    all_records: list[dict] = []
    for jf in json_files:
        records = json_mod.loads(Path(jf).read_text(encoding="utf-8"))
        console.print(f"  Loaded {len(records)} records from {Path(jf).name}")
        all_records.extend(records)

    console.print(f"\n[bold]Total records to index: {len(all_records)}[/bold]")

    # --- 3. Build embed texts + metadata ---
    ids, documents, metadatas = [], [], []
    skipped = 0
    for record in all_records:
        rid = record.get("record_id")
        if not rid:
            skipped += 1
            continue
        ids.append(rid)
        documents.append(build_embed_text(record))
        metadatas.append({
            "doc_id": record.get("doc_id", "unknown"),
            "doc_type": record.get("doc_type", "unknown"),
            "year": record.get("year") or 0,
            "sector": record.get("sector", "Unknown"),
            "canonical_sector": canonical_sector(record.get("sector", "Unknown")),
            "policy_area": record.get("policy_area", "General"),
            "full_record": json_mod.dumps(record),
        })

    if skipped:
        console.print(f"[yellow]Skipped {skipped} records with no record_id[/yellow]")

    # --- 4. Batch upsert ---
    batch_size = 500
    for i in range(0, len(ids), batch_size):
        end = min(i + batch_size, len(ids))
        collection.add(ids=ids[i:end], documents=documents[i:end], metadatas=metadatas[i:end])
        console.print(f"  Indexed batch {i // batch_size + 1} ({end}/{len(ids)})")

    # --- 5. Summary ---
    console.print(f"\n[bold green]Re-index complete![/bold green]")
    table = Table(title="ChromaDB Index")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="magenta")
    table.add_row("Total Records", str(collection.count()))
    table.add_row("JSON Files", str(len(json_files)))

    # Canonical sector distribution
    from indian_portfolio_agent.store.sector_map import all_canonical_sectors
    table.add_row("Canonical Sectors", str(len(all_canonical_sectors())))
    console.print(table)

    # Show sample embed text
    sample = collection.peek(limit=1)
    if sample and sample.get("documents"):
        console.print("\n[dim]Sample embed text:[/dim]")
        console.print(f"[dim]{sample['documents'][0]}[/dim]")


def main():
    parser = argparse.ArgumentParser(description="IndianPortfolioAgent Data Ingestion CLI")
    parser.add_argument("command", choices=["download", "extract", "reindex"],
                        help="Command to run")
    parser.add_argument("--pages", type=int, default=5, help="Max pages to scrape for NITI Aayog (default: 5)")
    parser.add_argument("--pdf", type=str, default=None, help="Specific PDF filename to process (for extract)")
    parser.add_argument("--force", action="store_true", help="Force re-extraction even if already done")
    
    args = parser.parse_args()
    
    if args.command == "download":
        download_niti_reports(max_pages=args.pages)
    elif args.command == "extract":
        run_structured_extraction(target_pdf=args.pdf, force=args.force)
    elif args.command == "reindex":
        run_reindex()

if __name__ == "__main__":
    main()
