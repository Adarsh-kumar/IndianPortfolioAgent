#!/usr/bin/env python3
"""
Phase 2 Automated Test — Validates the full extraction pipeline on a single PDF.

Tests:
1. Section splitting: echapter_2024.pdf → sections with required fields
2. LLM extraction: one section → structured records with schema compliance
3. ChromaDB indexing: records indexed with correct metadata
4. Dossier assembly: formatted chronological dossier string

Usage:
    cd /Users/adarshkumar/workspace/github.com/IndianPortfolioAgent
    .venv/bin/python scripts/test_phase2_pipeline.py
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

# Add project to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))


def test_section_splitting():
    """Test 1: Section splitting on echapter_2022.pdf."""
    print("=" * 60)
    print("TEST 1: Section Splitting")
    print("=" * 60)

    from indian_portfolio_agent.parse.pdf import pdf_bytes_to_text
    from indian_portfolio_agent.parse.section_splitter import split_into_sections

    pdf_path = Path("policy_docs/economic_survey/echapter_2022.pdf")
    assert pdf_path.exists(), f"PDF not found: {pdf_path}"

    raw_bytes = pdf_path.read_bytes()
    text = pdf_bytes_to_text(raw_bytes)
    print(f"  Extracted {len(text)} chars from PDF")

    sections = split_into_sections(text, "economic_survey", "echapter_2022", 2022)
    print(f"  Split into {len(sections)} sections")

    # Assertions
    assert len(sections) >= 3, f"Expected at least 3 sections, got {len(sections)}"

    required_keys = {"section_id", "doc_id", "doc_type", "year", "heading", "page_range", "raw_text", "char_count"}
    for i, s in enumerate(sections):
        missing = required_keys - set(s.keys())
        assert not missing, f"Section {i} missing keys: {missing}"
        assert s["doc_id"] == "echapter_2022"
        assert s["doc_type"] == "economic_survey"
        assert s["year"] == 2022
        assert s["char_count"] > 0
        assert len(s["raw_text"]) > 0

    print(f"  ✅ All {len(sections)} sections have required metadata")
    print(f"  Section headings:")
    for s in sections[:10]:
        print(f"    - [{s['char_count']:,} chars] {s['heading'][:80]}")
    if len(sections) > 10:
        print(f"    ... and {len(sections) - 10} more")

    return sections


def test_extraction(sections: list[dict]):
    """Test 2: LLM extraction on a single section."""
    print("\n" + "=" * 60)
    print("TEST 2: LLM Structured Extraction (single section)")
    print("=" * 60)

    from indian_portfolio_agent.parse.structured_extractor import (
        extract_records,
        build_embed_text,
        should_skip_section,
    )

    # Pick a moderately-sized content section (2000-20000 chars, skip tiny and giant ones)
    target_section = None
    for s in sections:
        if not should_skip_section(s) and 2000 < s["char_count"] < 20000:
            target_section = s
            break

    # Fallback: any non-skipped section > 2000 chars
    if target_section is None:
        for s in sections:
            if not should_skip_section(s) and s["char_count"] > 2000:
                target_section = s
                break

    assert target_section is not None, "No suitable section found for extraction test"
    print(f"  Testing section: {target_section['heading'][:80]}")
    print(f"  Section size: {target_section['char_count']:,} chars")

    records = extract_records(target_section, "economic_survey")
    print(f"  Extracted {len(records)} records")

    assert len(records) > 0, "Expected at least 1 record from a content section"

    # Validate required fields
    es_required = {"record_id", "doc_id", "doc_type", "year", "sector", "policy_area",
                   "source_heading", "source_pages"}
    for i, r in enumerate(records):
        missing = es_required - set(r.keys())
        assert not missing, f"Record {i} missing keys: {missing}"
        assert r["doc_id"] == "echapter_2022"
        assert r["doc_type"] == "economic_survey"
        assert r["year"] == 2022
        assert r["record_id"].startswith("REC-")

    print(f"  ✅ All {len(records)} records have required metadata")

    # Test embed text builder
    for r in records:
        embed = build_embed_text(r)
        assert len(embed) > 50, f"Embed text too short: {len(embed)}"
        assert "ECONOMIC_SURVEY" in embed
        assert "2022" in embed

    print(f"  ✅ Embed text builder working correctly")
    print(f"  Sample records:")
    for r in records[:3]:
        print(f"    - [{r['sector']}] {r['policy_area']}")

    return records


def test_chromadb_indexing(records: list[dict]):
    """Test 3: ChromaDB indexing and retrieval."""
    print("\n" + "=" * 60)
    print("TEST 3: ChromaDB Indexing + Metadata Query")
    print("=" * 60)

    import chromadb
    from indian_portfolio_agent.parse.structured_extractor import build_embed_text
    from indian_portfolio_agent.store.paths import ensure_dirs

    # Save a copy to the actual structured directory for the user to see
    paths = ensure_dirs()
    test_out = paths.structured_dir / "test_extraction_result.json"
    test_out.write_text(json.dumps(records, indent=2))
    print(f"  ✅ Saved test records to: {test_out}")

    # Use a temp directory for the test DB to avoid polluting the main DB
    with tempfile.TemporaryDirectory() as tmpdir:
        client = chromadb.PersistentClient(path=tmpdir)
        collection = client.get_or_create_collection(name="structured_records")

        # Index records
        ids = []
        documents = []
        metadatas = []

        for record in records:
            rid = record["record_id"]
            embed_text = build_embed_text(record)

            ids.append(rid)
            documents.append(embed_text)
            metadatas.append({
                "doc_id": record.get("doc_id", "unknown"),
                "doc_type": record.get("doc_type", "unknown"),
                "year": record.get("year") or 0,
                "sector": record.get("sector", "Unknown"),
                "policy_area": record.get("policy_area", "General"),
                "full_record": json.dumps(record),
            })

        collection.add(ids=ids, documents=documents, metadatas=metadatas)
        print(f"  Indexed {collection.count()} records into temp ChromaDB")

        assert collection.count() == len(records), "Count mismatch"

        # Test metadata filter query
        sectors = list(set(r["sector"] for r in records))
        test_sector = sectors[0]
        results = collection.get(
            where={"sector": {"$eq": test_sector}},
            include=["metadatas"],
        )

        assert results and len(results["metadatas"]) > 0, f"No results for sector={test_sector}"
        print(f"  ✅ Metadata filter query working: {len(results['metadatas'])} results for sector='{test_sector}'")

        # Verify full_record can be parsed back
        for m in results["metadatas"]:
            parsed = json.loads(m["full_record"])
            assert parsed["sector"] == test_sector
            assert parsed["year"] == 2022

        print(f"  ✅ full_record JSON round-trip verified")

        return collection, records


def test_dossier_assembly(collection, records: list[dict]):
    """Test 4: Dossier assembly from ChromaDB."""
    print("\n" + "=" * 60)
    print("TEST 4: Dossier Assembly")
    print("=" * 60)

    from indian_portfolio_agent.retrieve.dossier import retrieve_sector_dossier

    sectors = list(set(r["sector"] for r in records))
    test_sector = sectors[0]

    dossier = retrieve_sector_dossier(test_sector, collection)

    assert len(dossier) > 100, f"Dossier too short: {len(dossier)} chars"
    assert test_sector.upper() in dossier, "Sector name not in dossier header"
    assert "INTENT" in dossier or "EXECUTION" in dossier, "Missing INTENT/EXECUTION tags"

    print(f"  ✅ Dossier for '{test_sector}' generated ({len(dossier)} chars)")
    print(f"\n  --- Dossier Preview ---")
    preview_lines = dossier.split("\n")[:20]
    for line in preview_lines:
        print(f"  {line}")
    if len(dossier.split("\n")) > 20:
        print(f"  ... ({len(dossier.split(chr(10)))} total lines)")


def main():
    print("🔬 Phase 2 Pipeline Automated Test")
    print("Target: echapter_2022.pdf")
    print()

    try:
        # Test 1: Section splitting
        sections = test_section_splitting()

        # Test 2: LLM extraction (on one section)
        records = test_extraction(sections)

        # Test 3: ChromaDB indexing
        collection, records = test_chromadb_indexing(records)

        # Test 4: Dossier assembly
        test_dossier_assembly(collection, records)

        print("\n" + "=" * 60)
        print("🎉 ALL TESTS PASSED!")
        print("=" * 60)
        print(f"\nSummary:")
        print(f"  - Sections extracted: {len(sections)}")
        print(f"  - Records from single section: {len(records)}")
        print(f"  - ChromaDB indexing: ✅")
        print(f"  - Dossier assembly: ✅")
        print(f"\nPipeline is ready. You can now run full extraction:")
        print(f"  .venv/bin/python -m indian_portfolio_agent.cli.ingest extract")

    except AssertionError as e:
        print(f"\n❌ TEST FAILED: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ UNEXPECTED ERROR: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
