"""
Phase 2 — Layer 1: Font-aware Section Splitter

Splits a PDF into logical sections (chapters / sub-chapters) using
font-metadata from PyMuPDF rather than brittle regex patterns.

How it works:
  1. extract_pages() provides blocks tagged as "heading" or "body" based on
     auto-detected font hierarchy (size + bold).
  2. This module walks those blocks page-by-page. Every time a heading block
     appears, it starts a new section.
  3. Sections shorter than MIN_SECTION_CHARS are merged forward into the next
     section to avoid micro-fragments.
  4. Non-content sections (glossary, appendix, etc.) are tagged for skipping.
"""

from __future__ import annotations

import re
from uuid import uuid4

from indian_portfolio_agent.parse.pdf import PageContent, FontProfile, extract_pages

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

MIN_SECTION_CHARS = 300  # merge sections shorter than this into the next

# A heading font must be at least this much larger than body text before it is
# allowed to start a new section.  Anything closer to body size is treated as an
# inline sub-heading.
SECTION_BREAK_SIZE_RATIO = 1.15

# Page marker (used by downstream consumers to track page numbers)
_PAGE_RE = re.compile(r"\[page\s+(\d+)\]")


# ---------------------------------------------------------------------------
# Section assembly
# ---------------------------------------------------------------------------

def _heading_level(font_size: float, profile: FontProfile) -> int:
    """
    Map a heading's font size to a hierarchy level (1=top chapter, 2=section, …).
    Smaller heading fonts → higher level number.
    """
    for i, sz in enumerate(profile.heading_sizes):
        if font_size >= sz - 0.5:  # small tolerance for rounding
            return i + 1
    # Bold body-size headings → lowest heading level
    return len(profile.heading_sizes) + 1


def split_into_sections(
    text_or_bytes: str | bytes,
    doc_type: str,
    doc_id: str,
    year: int | None = None,
) -> list[dict]:
    """
    Split a PDF into logical sections using font-based heading detection.

    Accepts either raw PDF bytes (preferred — triggers full font-aware
    extraction) or pre-extracted text (legacy compatibility — falls back to a
    simpler heuristic).

    Args:
        text_or_bytes: Raw PDF bytes or previously-extracted text string.
        doc_type: "economic_survey" or "niti_aayog"
        doc_id: Document identifier
        year: Publication year

    Returns:
        List of section dicts with keys:
            section_id, doc_id, doc_type, year, heading, heading_level,
            page_range, raw_text, char_count, has_tables
    """
    # ── If caller gives us raw bytes, use the full font-aware pipeline ──
    if isinstance(text_or_bytes, bytes):
        # extract_tables=True: policy documents carry their hard numbers in
        # tables.  These were being extracted and then thrown away.
        pages, profile = extract_pages(text_or_bytes, extract_tables=True)
        return _split_from_pages(pages, profile, doc_type, doc_id, year)

    # ── Legacy path: text string (e.g. from tests) ──
    return _split_from_text(text_or_bytes, doc_type, doc_id, year)


# ---------------------------------------------------------------------------
# Primary path: font-based splitting from PageContent blocks
# ---------------------------------------------------------------------------

def _split_from_pages(
    pages: list[PageContent],
    profile: FontProfile,
    doc_type: str,
    doc_id: str,
    year: int | None,
) -> list[dict]:
    """Walk PageContent blocks and split on heading boundaries."""

    # Which heading levels may start a new section?
    #
    # Counting levels ("the top 3") is wrong: whether the 3rd-largest heading
    # font is a chapter title or near-body emphasis depends entirely on the
    # document.  In echapter_2023 the sizes were [24.0, 14.0, 11.0] against
    # 10.0pt body text, so 11.0pt — 10% above body — became a section break and
    # shattered the document into 851 sections (~100 for every other year).
    #
    # Decide on font size relative to body text instead.
    breakable = [
        sz for sz in profile.heading_sizes
        if sz >= profile.body_size * SECTION_BREAK_SIZE_RATIO
    ]
    if not breakable and profile.heading_sizes:
        # No heading is clearly larger than body — fall back to the largest.
        breakable = [profile.heading_sizes[0]]
    max_split_level = len(breakable) if breakable else 1

    sections: list[dict] = []
    current_heading = "Preamble"
    current_level = 99
    current_parts: list[str] = []
    current_pages: set[int] = set()
    has_tables = False

    def _flush() -> None:
        nonlocal current_parts, current_pages, has_tables
        body = "\n".join(current_parts).strip()
        if not body:
            return
        sorted_pages = sorted(current_pages)
        sections.append({
            "section_id": f"SEC-{uuid4().hex[:10]}",
            "doc_id": doc_id,
            "doc_type": doc_type,
            "year": year,
            "heading": current_heading[:200],
            "heading_level": current_level,
            "page_range": [sorted_pages[0], sorted_pages[-1]] if sorted_pages else [],
            "raw_text": body,
            "char_count": len(body),
            "has_tables": has_tables,
        })
        current_parts = []
        current_pages = set()
        has_tables = False

    for page in pages:
        for blk in page.blocks:
            if blk.role == "heading":
                level = _heading_level(blk.font_size, profile)
                heading_text = blk.text.strip().replace("\n", " ")

                # Only start a new section for top-level headings
                # Lower-level headings become inline sub-headings within the section
                if current_parts and level <= max_split_level:
                    _flush()
                    current_heading = heading_text
                    current_level = level
                elif not current_parts:
                    # First heading in the document
                    current_heading = heading_text
                    current_level = level

                # Include heading text in the body so the LLM sees it
                current_parts.append(f"[page {page.page_num}]")
                current_parts.append(heading_text)
                current_pages.add(page.page_num)

            elif blk.role in ("body", "caption"):
                if not current_parts:
                    # Text before any heading → add page marker
                    current_parts.append(f"[page {page.page_num}]")
                current_parts.append(blk.text)
                current_pages.add(page.page_num)

        # Append this page's tables to whichever section is open, so the
        # numbers they carry reach the extraction LLM.
        for table_md in page.tables_md:
            if not current_parts:
                current_parts.append(f"[page {page.page_num}]")
            current_parts.append(table_md)
            current_pages.add(page.page_num)
            has_tables = True

    _flush()  # last section

    # Merge tiny sections into the following section
    merged = _merge_small_sections(sections)
    return merged


def _merge_small_sections(sections: list[dict], min_chars: int = MIN_SECTION_CHARS) -> list[dict]:
    """Merge sections shorter than min_chars into their successor."""
    if not sections:
        return sections

    merged: list[dict] = []
    carry: dict | None = None

    for sec in sections:
        if carry is not None:
            # Prepend the carried section's text into this one.  Keep the
            # carried heading in the body and in merged_headings: dropping it
            # loses the only label for that content, and hides it from the
            # non-content (glossary/annex) skip check.
            merged_headings = list(carry.get("merged_headings", []))
            if carry.get("heading"):
                merged_headings.append(carry["heading"])
            merged_headings.extend(sec.get("merged_headings", []))
            sec = {
                **sec,
                "raw_text": carry["raw_text"] + "\n\n" + sec["raw_text"],
                "char_count": carry["char_count"] + sec["char_count"],
                "page_range": _merge_page_ranges(carry.get("page_range", []), sec.get("page_range", [])),
                "merged_headings": merged_headings,
            }
            carry = None

        if sec["char_count"] < min_chars:
            carry = sec
        else:
            merged.append(sec)

    # If the last section was too small, attach to the previous one
    if carry is not None:
        if merged:
            prev = merged[-1]
            tail_headings = list(prev.get("merged_headings", []))
            if carry.get("heading"):
                tail_headings.append(carry["heading"])
            tail_headings.extend(carry.get("merged_headings", []))
            merged[-1] = {
                **prev,
                "raw_text": prev["raw_text"] + "\n\n" + carry["raw_text"],
                "char_count": prev["char_count"] + carry["char_count"],
                "page_range": _merge_page_ranges(prev.get("page_range", []), carry.get("page_range", [])),
                "merged_headings": tail_headings,
            }
        else:
            merged.append(carry)

    return merged


def _merge_page_ranges(a: list[int], b: list[int]) -> list[int]:
    all_pages = list(set(a) | set(b))
    if not all_pages:
        return []
    return [min(all_pages), max(all_pages)]


# ---------------------------------------------------------------------------
# Legacy fallback: text-based splitting (used when bytes not available)
# ---------------------------------------------------------------------------

def _split_from_text(text: str, doc_type: str, doc_id: str, year: int | None) -> list[dict]:
    """
    Simple heading-heuristic split for pre-extracted text.
    Uses bold/uppercase detection as a proxy for headings when no font data.
    """
    lines = text.split("\n")
    sections: list[dict] = []
    current_heading = "Preamble"
    current_parts: list[str] = []
    current_pages: set[int] = set()

    for line in lines:
        stripped = line.strip()

        # Track page markers
        page_match = _PAGE_RE.match(stripped)
        if page_match:
            current_pages.add(int(page_match.group(1)))
            current_parts.append(stripped)
            continue

        # Heading heuristic: ALL-CAPS line < 120 chars, or numbered heading
        is_heading = False
        if stripped and len(stripped) < 120:
            if stripped.isupper() and len(stripped) > 5:
                is_heading = True
            elif re.match(r"^\d+\.\d+\s+\S", stripped):
                is_heading = True
            elif re.match(r"^Chapter\s+", stripped, re.IGNORECASE):
                is_heading = True

        if is_heading and current_parts:
            body = "\n".join(current_parts).strip()
            if body:
                sorted_pages = sorted(current_pages)
                sections.append({
                    "section_id": f"SEC-{uuid4().hex[:10]}",
                    "doc_id": doc_id,
                    "doc_type": doc_type,
                    "year": year,
                    "heading": current_heading[:200],
                    "heading_level": 1,
                    "page_range": [sorted_pages[0], sorted_pages[-1]] if sorted_pages else [],
                    "raw_text": body,
                    "char_count": len(body),
                })
            current_heading = stripped
            current_parts = [stripped]
            current_pages = set()
        else:
            current_parts.append(line)

    # Flush last
    if current_parts:
        body = "\n".join(current_parts).strip()
        if body:
            sorted_pages = sorted(current_pages)
            sections.append({
                "section_id": f"SEC-{uuid4().hex[:10]}",
                "doc_id": doc_id,
                "doc_type": doc_type,
                "year": year,
                "heading": current_heading[:200],
                "heading_level": 1,
                "page_range": [sorted_pages[0], sorted_pages[-1]] if sorted_pages else [],
                "raw_text": body,
                "char_count": len(body),
            })

    return _merge_small_sections(sections)
