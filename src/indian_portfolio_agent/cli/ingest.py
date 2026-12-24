import json as json_mod
import os
import re
import time
import argparse
import requests
import urllib3
from pathlib import Path
from urllib.parse import unquote, urlparse
from bs4 import BeautifulSoup
from rich.console import Console
from rich.table import Table

import chromadb
from indian_portfolio_agent.store.paths import ensure_dirs

# NITI Aayog's TLS chain is frequently misconfigured; certificate verification
# is disabled only for those scraped downloads, and content is validated
# (Content-Type + %PDF magic bytes) before anything is written to disk.
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
console = Console()

# Persist extraction progress every N completed batches rather than rewriting
# the whole (growing) record list after each one.
SAVE_EVERY_N_BATCHES = 5

# ChromaDB writes in chunks of this many records.
INDEX_BATCH_SIZE = 500

# Pinned explicitly: relying on Chroma's implicit default means an upgrade can
# silently change the embedding space out from under an existing index.
EMBEDDING_MODEL = "all-MiniLM-L6-v2"


def _write_json_atomic(path: Path, payload: object) -> None:
    """Serialise JSON to a temp file, then rename over the target.

    A crash partway through a direct write leaves truncated JSON that the next
    run cannot read.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".tmp-{os.getpid()}")
    tmp.write_text(json_mod.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def get_embedding_function():
    """The embedding function backing the vector index.

    Named explicitly rather than left to Chroma's implicit default so that an
    upgrade which changes that default cannot silently invalidate the index.
    This is the same MiniLM model Chroma has defaulted to, via its bundled ONNX
    runtime — no extra dependency.
    """
    from chromadb.utils import embedding_functions

    return embedding_functions.ONNXMiniLM_L6_V2()


def _get_collection(paths, *, reset: bool = False):
    """Open (or create) the structured_records collection.

    The embedding function is named explicitly rather than left to Chroma's
    implicit default, so an upgrade that changes that default cannot silently
    invalidate an existing index.
    """
    db_path = paths.data_dir / "vector_db"
    if reset:
        import shutil
        if db_path.exists():
            shutil.rmtree(db_path)
            console.print(f"[yellow]Deleted old vector DB at {db_path}[/yellow]")
    db_path.mkdir(parents=True, exist_ok=True)

    client = chromadb.PersistentClient(path=str(db_path))
    try:
        return client.get_or_create_collection(
            name="structured_records",
            embedding_function=get_embedding_function(),
            metadata={"embedding_model": EMBEDDING_MODEL},
        )
    except Exception as e:
        # An existing collection built with a different embedding function
        # cannot be extended — its vectors live in another space.
        raise SystemExit(
            f"Vector DB at {db_path} was built with a different embedding "
            f"function ({e}).\nRun 'ingest reindex' to rebuild it with "
            f"{EMBEDDING_MODEL}."
        ) from e


def _index_records(collection, records: list[dict], build_embed_text, canonical_sector) -> int:
    """Upsert records into ChromaDB. Returns the number indexed.

    Uses upsert rather than add so re-running the pipeline over already-indexed
    records refreshes them instead of raising on duplicate IDs.
    """
    from indian_portfolio_agent.analysis.axes import enrich_record_axes

    ids, documents, metadatas = [], [], []
    for raw_record in records:
        rid = raw_record.get("record_id")
        if not rid:
            continue
        record = enrich_record_axes(raw_record)
        ids.append(rid)
        documents.append(build_embed_text(record))
        metadatas.append({
            "doc_id": record.get("doc_id", "unknown"),
            "doc_type": record.get("doc_type", "unknown"),
            "year": record.get("year") or 0,
            "sector": record.get("sector", "Unknown"),
            "canonical_sector": canonical_sector(record.get("sector", "Unknown")),
            "policy_area": record.get("policy_area", "General"),
            "policy_lever": record["policy_lever"],
            "lever_direction": record["lever_direction"],
            "full_record": json_mod.dumps(record),
        })

    for i in range(0, len(ids), INDEX_BATCH_SIZE):
        end = min(i + INDEX_BATCH_SIZE, len(ids))
        collection.upsert(
            ids=ids[i:end], documents=documents[i:end], metadatas=metadatas[i:end]
        )
    return len(ids)


def resolve_doc_year(pdf_path: Path, source_url: str | None = None) -> tuple[int, str]:
    """Resolve a document's publication year. Returns ``(year, source)``.

    A bare ``20\\d\\d`` search over the filename leaves the large majority of
    NITI Aayog reports at year 0, which breaks the chronological ordering the
    dossier depends on.  Fall back through progressively weaker signals.
    """
    stem = pdf_path.stem

    # 1. A four-digit year in the filename, preferring a standalone token
    #    (e.g. "...-2024-Report") over one embedded in a date like "26052020".
    for pattern in (r"(?:^|[^\d])(20\d\d)(?:[^\d]|$)", r"(20\d\d)"):
        matches = re.findall(pattern, stem)
        if matches:
            years = [int(y) for y in matches if 2000 <= int(y) <= 2100]
            if years:
                return max(years), "filename"

    # 2. The year segment in the source URL, e.g. /sites/default/files/2026-02/
    if source_url:
        url_match = re.search(r"/(20\d\d)-\d\d/", source_url)
        if url_match:
            return int(url_match.group(1)), "url"

    # 3. The PDF's own creation-date metadata.
    try:
        import pymupdf
        with pymupdf.open(pdf_path) as doc:
            created = str(doc.metadata.get("creationDate", "") or "")
        meta_match = re.search(r"(20\d\d)", created)
        if meta_match:
            return int(meta_match.group(1)), "pdf_metadata"
    except Exception:
        pass

    return 0, "unresolved"

def _safe_filename_from_url(url: str) -> str:
    """Derive a clean local filename from a URL.

    URLs are percent-encoded, so a naive ``url.split("/")[-1]`` produces names
    like ``Transforming%20India%27s%20Gold%20Market.pdf`` — which then becomes
    the ``doc_id`` carried through every downstream record.
    """
    raw = urlparse(url).path.split("/")[-1]
    name = unquote(raw).strip()
    # Collapse whitespace and strip separators that complicate shell/glob use.
    name = re.sub(r"\s+", " ", name)
    name = name.replace("/", "-").replace("\\", "-")
    if not name.lower().endswith(".pdf"):
        name += ".pdf"
    return name


def _download_pdf(url: str, dest: Path, *, attempts: int = 3, timeout: int = 60) -> str | None:
    """Download and validate one PDF. Returns an error string, or None on success.

    Writes to a temp file and renames only after the content is confirmed to be
    a PDF, so an HTML error page can never masquerade as a report on disk.
    """
    last_error = "unknown error"
    for attempt in range(attempts):
        try:
            r = requests.get(url, verify=False, timeout=timeout, stream=True)
        except requests.RequestException as e:
            last_error = f"{type(e).__name__}: {e}"
            if attempt < attempts - 1:
                time.sleep(2 ** attempt)
            continue

        if r.status_code != 200:
            last_error = f"HTTP {r.status_code}"
            if r.status_code in (429, 500, 502, 503, 504) and attempt < attempts - 1:
                time.sleep(2 ** attempt)
                continue
            return last_error

        content_type = r.headers.get("Content-Type", "").lower()
        if content_type and "pdf" not in content_type and "octet-stream" not in content_type:
            return f"not a PDF (Content-Type: {content_type})"

        tmp = dest.with_suffix(f".part-{os.getpid()}")
        try:
            with tmp.open("wb") as fh:
                for chunk in r.iter_content(chunk_size=65_536):
                    if chunk:
                        fh.write(chunk)
            # Validate magic bytes before accepting the file.
            with tmp.open("rb") as fh:
                if fh.read(5) != b"%PDF-":
                    tmp.unlink(missing_ok=True)
                    return "content is not a PDF (bad magic bytes)"
            os.replace(tmp, dest)
            return None
        except OSError as e:
            tmp.unlink(missing_ok=True)
            last_error = f"write failed: {e}"

    return last_error


def download_niti_reports(max_pages=5, items_per_page=50):
    """
    Scrapes NITI Aayog website and downloads PDF reports to policy_docs/niti_aayog.
    """
    target_dir = ensure_dirs().niti_aayog_dir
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

    downloaded = 0
    skipped = 0
    failures: list[tuple[str, str]] = []

    for url in download_urls:
        filename = _safe_filename_from_url(url)
        local_path = target_dir / filename

        if local_path.exists():
            skipped += 1
            continue

        console.print(f"Downloading: {filename}...")
        error = _download_pdf(url, local_path)
        if error is None:
            downloaded += 1
        else:
            failures.append((filename, error))
            console.print(f"[red]Failed: {filename} — {error}[/red]")

    console.print("\n[bold green]Download process complete.[/bold green]")
    table = Table(title="Download Results")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="magenta")
    table.add_row("Downloaded", str(downloaded))
    table.add_row("Already present", str(skipped))
    table.add_row("Failed", str(len(failures)))
    console.print(table)

    if failures:
        console.print("\n[yellow]Failed downloads:[/yellow]")
        for name, err in failures[:20]:
            console.print(f"  [dim]{name}: {err}[/dim]")


def run_structured_extraction(target_pdf: str | None = None, force: bool = False):
    """
    Phase 2 Structured Extraction Pipeline with State Machine:
    PDF → Section Split → LLM Extract → Structured JSON → ChromaDB Index

    State machine per document::

        pending → splitting → extracting → done
                     │             │           ▲
                     ▼             ▼           │
                   failed       partial ───────┘
                                (resumable: re-run to retry the gaps)

    Args:
        target_pdf: Optional specific PDF filename to process.
        force: If True, resets state and re-processes from scratch.
    """
    import concurrent.futures

    from indian_portfolio_agent.parse.section_splitter import split_into_sections
    from indian_portfolio_agent.parse.structured_extractor import (
        extract_batch,
        build_batches,
        build_embed_text,
        dedupe_records,
        should_skip_section,
    )
    from indian_portfolio_agent.store.extraction_state import ExtractionStateStore
    from indian_portfolio_agent.store.sector_map import canonical_sector

    console.print("[bold green]Starting Phase 2 Structured Extraction Pipeline...[/bold green]")
    paths = ensure_dirs()

    # --- state store & vector DB ---
    store = ExtractionStateStore(paths.state_dir)
    collection = _get_collection(paths)

    # --- gather PDFs ---
    sources = [
        {"root": paths.economic_survey_dir, "source_tag": "economic_survey"},
        {"root": paths.niti_aayog_dir, "source_tag": "niti_aayog"},
    ]

    all_pdfs: list[dict] = []
    for s in sources:
        if s["root"].exists():
            for p in sorted(s["root"].iterdir()):
                if p.is_file() and p.suffix.lower() == ".pdf":
                    if target_pdf and p.name != target_pdf:
                        continue
                    year, year_source = resolve_doc_year(p)
                    all_pdfs.append({
                        "path": p,
                        "year": year,
                        "year_source": year_source,
                        "source": s["source_tag"],
                    })

    console.print(f"[yellow]Found {len(all_pdfs)} PDFs total.[/yellow]")
    undated = [d["path"].name for d in all_pdfs if not d["year"]]
    if undated:
        console.print(
            f"[yellow]{len(undated)} PDF(s) have no resolvable year — their records "
            f"will not sort chronologically in the dossier.[/yellow]"
        )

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
                except Exception:
                    console.print(f"    [red]Failed to load cached JSON for {doc_id}.[/red]")
                    continue

                # Compare the full ID set, not just the first record: a
                # partially-indexed document otherwise looks fully present.
                wanted = {r.get("record_id") for r in loaded if r.get("record_id")}
                if wanted:
                    present = set(collection.get(ids=list(wanted))["ids"] or [])
                    missing = wanted - present
                    if missing:
                        console.print(
                            f"    [yellow]Re-indexing {len(missing)} of {len(wanted)} "
                            f"records (missing from DB)...[/yellow]"
                        )
                        all_records_to_index.extend(
                            r for r in loaded if r.get("record_id") in missing
                        )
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

                failed_batches = 0
                done_since_save = 0

                with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as executor:
                    future_to_batch = {}
                    for batch_idx, batch in enumerate(batches):
                        future = executor.submit(extract_batch, batch, doc_type)
                        future_to_batch[future] = (batch_idx, batch)

                    for future in concurrent.futures.as_completed(future_to_batch):
                        batch_idx, batch = future_to_batch[future]
                        headings = [s.get("heading", "")[:40] for s in batch]
                        try:
                            result = future.result()
                        except Exception as e:
                            failed_batches += 1
                            store.mark_sections_failed(
                                doc_id, [s.get("_idx", -1) for s in batch]
                            )
                            console.print(
                                f"    [red]Batch {batch_idx + 1}/{len(batches)} raised: {e}[/red]"
                            )
                            continue

                        doc_records.extend(result.records)
                        batch_indices = [
                            s.get("_idx", -1) for s in batch if s.get("_idx", -1) >= 0
                        ]

                        if result.ok:
                            # Only checkpoint sections whose extraction succeeded.
                            for idx in batch_indices:
                                completed.add(idx)
                                ds.completed_sections.append(idx)
                            store.clear_failed_sections(doc_id, batch_indices)
                            console.print(
                                f"    [green]Batch {batch_idx + 1}/{len(batches)}[/green] "
                                f"({len(batch)} sections) -> {len(result.records)} records  "
                                f"[dim]{headings[0]}...[/dim]"
                            )
                        else:
                            # Leave these sections un-checkpointed so a plain
                            # re-run retries them instead of losing them.
                            failed_batches += 1
                            store.mark_sections_failed(doc_id, batch_indices)
                            console.print(
                                f"    [yellow]Batch {batch_idx + 1}/{len(batches)} incomplete[/yellow] "
                                f"({len(batch)} sections) -> {len(result.records)} records kept, "
                                f"will retry on next run  [dim]{headings[0]}...[/dim]"
                            )

                        # Persist periodically rather than rewriting the whole
                        # growing list after every single batch.
                        done_since_save += 1
                        if done_since_save >= SAVE_EVERY_N_BATCHES:
                            done_since_save = 0
                            store.save()
                            _write_json_atomic(json_file, doc_records)

                store.save()

            # Dedupe across the whole document, not just within a batch.
            # A batch that salvaged partial records is retried on resume, so its
            # survivors would otherwise be duplicated by the successful re-run.
            before_dedupe = len(doc_records)
            doc_records = dedupe_records(doc_records)
            if before_dedupe != len(doc_records):
                console.print(
                    f"  [dim]Removed {before_dedupe - len(doc_records)} duplicate "
                    f"record(s) across batches[/dim]"
                )
            _write_json_atomic(json_file, doc_records)

            console.print(f"  [green]Total records from {doc_id}: {len(doc_records)}[/green]")
            console.print(f"  [dim]Saved → {json_file}[/dim]")

            # STEP 3: Mark done only if every section actually completed.
            remaining = store.pending_section_count(doc_id, total_sec)
            if remaining:
                store.mark_partial(doc_id)
                console.print(
                    f"  [yellow]{doc_id}: {remaining} section(s) still incomplete — "
                    f"re-run 'ingest extract' to retry them.[/yellow]"
                )
            else:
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
        _index_records(collection, all_records_to_index, build_embed_text, canonical_sector)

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
    from indian_portfolio_agent.parse.structured_extractor import build_embed_text
    from indian_portfolio_agent.store.sector_map import canonical_sector

    paths = ensure_dirs()

    # --- 1. Nuke old DB entirely, then recreate with a pinned embedder ---
    collection = _get_collection(paths, reset=True)

    # --- 2. Load all structured JSONs ---
    # Match every document type. Globbing "echapter_*" silently excluded every
    # NITI Aayog record, i.e. the entire execution-vs-intent half of the corpus.
    json_files = sorted(
        p for p in paths.structured_dir.glob("*_structured.json")
        if not p.name.startswith("test_")
    )
    if not json_files:
        console.print("[red]No structured JSON files found in data/structured/[/red]")
        return

    all_records: list[dict] = []
    for jf in json_files:
        records = json_mod.loads(jf.read_text(encoding="utf-8"))
        console.print(f"  Loaded {len(records)} records from {jf.name}")
        all_records.extend(records)

    console.print(f"\n[bold]Total records to index: {len(all_records)}[/bold]")

    # --- 3+4. Build embed texts + metadata, then batch upsert ---
    skipped = sum(1 for r in all_records if not r.get("record_id"))
    if skipped:
        console.print(f"[yellow]Skipped {skipped} records with no record_id[/yellow]")

    indexed = _index_records(collection, all_records, build_embed_text, canonical_sector)
    console.print(f"  Indexed {indexed} records")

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
