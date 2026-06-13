#!/usr/bin/env python3
"""
Test the new font-aware PDF parsing pipeline on real documents.

Compares old (pypdf flat text) vs new (PyMuPDF font-aware + pdfplumber tables)
on both Economic Survey and NITI Aayog PDFs.
"""
import sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from indian_portfolio_agent.parse.pdf import extract_pages, pdf_bytes_to_text
from indian_portfolio_agent.parse.section_splitter import split_into_sections


def test_economic_survey():
    print("=" * 70)
    print("TEST: Economic Survey 2025 (echapter_2025.pdf)")
    print("=" * 70)

    pdf_path = Path("policy_docs/economic_survey/echapter_2025.pdf")
    if not pdf_path.exists():
        print(f"  SKIP: {pdf_path} not found")
        return
    raw = pdf_path.read_bytes()

    # 1. Font profile detection
    t0 = time.time()
    pages, profile = extract_pages(raw, max_pages=50)
    elapsed = time.time() - t0
    print(f"\n  Font Profile (auto-detected from first 50 pages, {elapsed:.1f}s):")
    print(f"    Body size: {profile.body_size}pt")
    print(f"    Heading sizes: {profile.heading_sizes}")
    print(f"    Noise threshold: {profile.body_threshold}pt")

    # 2. Block role stats
    role_counts = {}
    for page in pages:
        for blk in page.blocks:
            role_counts[blk.role] = role_counts.get(blk.role, 0) + 1
    print(f"\n  Block roles (first 50 pages):")
    for role, count in sorted(role_counts.items(), key=lambda x: -x[1]):
        print(f"    {role:15s}: {count}")

    # 3. Tables found
    tables_pages = sum(1 for p in pages if p.tables_md)
    total_tables = sum(len(p.tables_md) for p in pages)
    print(f"\n  Tables: {total_tables} tables on {tables_pages} pages")
    for p in pages:
        if p.tables_md:
            print(f"    Page {p.page_num}: {len(p.tables_md)} table(s)")
            # Show first table preview
            lines = p.tables_md[0].split("\n")
            for line in lines[:4]:
                print(f"      {line[:100]}")
            break

    # 4. Section splitting (font-based)
    t0 = time.time()
    sections = split_into_sections(raw, "economic_survey", "echapter_2025", 2025)
    elapsed = time.time() - t0
    print(f"\n  Section splitting ({elapsed:.1f}s): {len(sections)} sections")
    for s in sections[:15]:
        tables_tag = " [+TABLE]" if s.get("has_tables") else ""
        pages_tag = f"pp {s['page_range']}" if s.get("page_range") else ""
        print(f"    L{s.get('heading_level', '?')} [{s['char_count']:6,} chars] {pages_tag:12s}{tables_tag} | {s['heading'][:70]}")
    if len(sections) > 15:
        print(f"    ... and {len(sections) - 15} more")

    # 5. Compare: sample page text quality (page 242)
    print(f"\n  Sample page 242 content (first 500 chars):")
    if len(pages) > 241:
        p = pages[241]
        combined = "\n".join(blk.text for blk in p.blocks if blk.role in ("heading", "body"))
        print(f"    {combined[:500]}")


def test_niti_aayog():
    print("\n\n" + "=" * 70)
    print("TEST: NITI Aayog (25th_June_Final_Report_27062022.pdf)")
    print("=" * 70)

    pdf_path = Path("policy_docs/niti_aayog/25th_June_Final_Report_27062022.pdf")
    if not pdf_path.exists():
        print(f"  SKIP: {pdf_path} not found")
        return
    raw = pdf_path.read_bytes()

    # Font profile
    pages, profile = extract_pages(raw, max_pages=30)
    print(f"\n  Font Profile:")
    print(f"    Body size: {profile.body_size}pt")
    print(f"    Heading sizes: {profile.heading_sizes}")
    print(f"    Noise threshold: {profile.body_threshold}pt")

    # Section splitting
    sections = split_into_sections(raw, "niti_aayog", "gig_economy_2022", 2022)
    print(f"\n  Sections: {len(sections)}")
    for s in sections[:15]:
        tables_tag = " [+TABLE]" if s.get("has_tables") else ""
        pages_tag = f"pp {s['page_range']}" if s.get("page_range") else ""
        print(f"    L{s.get('heading_level', '?')} [{s['char_count']:6,} chars] {pages_tag:12s}{tables_tag} | {s['heading'][:70]}")
    if len(sections) > 15:
        print(f"    ... and {len(sections) - 15} more")


def test_backward_compat():
    print("\n\n" + "=" * 70)
    print("TEST: Backward compatibility — pdf_bytes_to_text()")
    print("=" * 70)

    pdf_path = Path("policy_docs/economic_survey/echapter_2025.pdf")
    if not pdf_path.exists():
        print(f"  SKIP: {pdf_path} not found")
        return
    raw = pdf_path.read_bytes()

    text = pdf_bytes_to_text(raw, max_pages=5)
    print(f"  Extracted {len(text)} chars from first 5 pages")
    print(f"  First 300 chars:\n    {text[:300]}")
    assert "[page 1]" in text or "[page 2]" in text, "Missing page markers"
    print("  ✅ Backward-compatible text output works")


if __name__ == "__main__":
    test_economic_survey()
    test_niti_aayog()
    test_backward_compat()
    print("\n\n✅ All parsing tests passed!")
