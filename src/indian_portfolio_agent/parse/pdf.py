"""
PDF text extraction using PyMuPDF (font-aware) + pdfplumber (tables).

Instead of extracting blind flat text (pypdf), this module:
1. Extracts text blocks with font-size and bold metadata (PyMuPDF).
2. Detects the document's heading hierarchy from font-size distribution.
3. Filters out chart/figure noise (small-font numeric fragments).
4. Extracts tables as Markdown via pdfplumber.
5. Returns a list of structured PageContent objects preserving layout context.
"""

from __future__ import annotations

import re
import statistics
from dataclasses import dataclass, field
from io import BytesIO
from typing import Literal

import pymupdf
import pdfplumber

# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

BlockRole = Literal["heading", "body", "table", "caption", "page_header", "page_footer", "noise"]


@dataclass
class TextBlock:
    """A single content block on a page."""
    text: str
    font_size: float
    is_bold: bool
    role: BlockRole
    bbox: tuple[float, float, float, float]  # (x0, y0, x1, y1)


@dataclass
class PageContent:
    """Structured representation of a single PDF page."""
    page_num: int  # 1-based
    width: float
    height: float
    blocks: list[TextBlock] = field(default_factory=list)
    tables_md: list[str] = field(default_factory=list)


@dataclass
class FontProfile:
    """Auto-detected font hierarchy for a document."""
    body_size: float
    heading_sizes: list[float]  # sorted descending; [chapter, section, subsection, ...]
    body_threshold: float  # blocks below this size are noise
    page_header_size: float | None = None


# ---------------------------------------------------------------------------
# Font hierarchy auto-detection
# ---------------------------------------------------------------------------

_NOISE_RE = re.compile(r"^[\d\s\.\,\-\+\%\$\₹\/\(\)]+$")  # pure numeric / axis labels

# A short margin string must appear on at least this fraction of pages (and this
# many pages) before it counts as running furniture rather than real content.
_MARGIN_REPEAT_FRACTION = 0.05
_MARGIN_REPEAT_MIN_PAGES = 3


def _normalise_margin_text(text: str) -> str:
    """Normalise margin text so per-page numbering does not defeat matching."""
    collapsed = re.sub(r"\s+", " ", text.strip().lower())
    return re.sub(r"\d+", "#", collapsed)


def _sample_page_indices(n_pages: int, sample_pages: int) -> list[int]:
    """Pick page indices spread across the whole document.

    Sampling only the first N pages profiles the front matter (cover, contents)
    of a 400-700 page report rather than its body.
    """
    if n_pages <= sample_pages:
        return list(range(n_pages))
    stride = n_pages / sample_pages
    return sorted({min(int(i * stride), n_pages - 1) for i in range(sample_pages)})


def _collect_repeated_margin_texts(
    doc: pymupdf.Document, n_pages: int
) -> frozenset[str]:
    """Find short top/bottom-of-page strings that repeat across many pages."""
    counts: dict[str, int] = {}
    for pg_idx in range(n_pages):
        page = doc[pg_idx]
        height = page.rect.height
        seen_on_page: set[str] = set()
        for blk in page.get_text("dict", flags=pymupdf.TEXT_PRESERVE_WHITESPACE)["blocks"]:
            if blk["type"] != 0:
                continue
            y_top, y_bottom = blk["bbox"][1], blk["bbox"][3]
            if not (y_top < height * 0.05 or y_bottom > height * 0.95):
                continue
            text = "".join(
                span.get("text", "")
                for line in blk.get("lines", [])
                for span in line.get("spans", [])
            ).strip()
            if text and len(text) < 80:
                seen_on_page.add(_normalise_margin_text(text))
        for key in seen_on_page:
            counts[key] = counts.get(key, 0) + 1

    threshold = max(_MARGIN_REPEAT_MIN_PAGES, int(n_pages * _MARGIN_REPEAT_FRACTION))
    return frozenset(text for text, count in counts.items() if count >= threshold)


def _detect_font_profile(doc: pymupdf.Document, sample_pages: int = 60) -> FontProfile:
    """
    Analyse font-size distribution across a sample of pages to auto-detect
    the body-text size and heading hierarchy — no hardcoded regex needed.
    """
    size_char_counts: dict[float, int] = {}
    size_bold_counts: dict[float, int] = {}

    for pg_idx in _sample_page_indices(len(doc), sample_pages):
        page = doc[pg_idx]
        for blk in page.get_text("dict", flags=pymupdf.TEXT_PRESERVE_WHITESPACE)["blocks"]:
            if blk["type"] != 0:  # skip images
                continue
            for line in blk.get("lines", []):
                for span in line.get("spans", []):
                    txt = span.get("text", "").strip()
                    if not txt:
                        continue
                    sz = round(span["size"], 1)
                    is_bold = bool(span.get("flags", 0) & 16)
                    size_char_counts[sz] = size_char_counts.get(sz, 0) + len(txt)
                    if is_bold:
                        size_bold_counts[sz] = size_bold_counts.get(sz, 0) + len(txt)

    if not size_char_counts:
        return FontProfile(body_size=12.0, heading_sizes=[], body_threshold=8.0)

    # Body text = the font size carrying the MOST characters
    body_size = max(size_char_counts, key=size_char_counts.get)

    # Heading sizes = sizes notably LARGER than body that are predominantly bold
    heading_sizes: list[float] = []
    body_char_count = size_char_counts[body_size]
    for sz in sorted(size_char_counts.keys(), reverse=True):
        if sz <= body_size:
            continue
        bold_ratio = size_bold_counts.get(sz, 0) / max(size_char_counts[sz], 1)
        char_count = size_char_counts[sz]

        # Skip one-off decorative text (too little content to be a heading class)
        if char_count < 30:
            continue

        # Skip sizes that carry a ton of text — they behave as body, not headings
        # (heading sizes typically carry <10% of body-text volume)
        if char_count > body_char_count * 0.3:
            continue

        # For sizes close to body (within 25%), require strong bold signal
        if sz < body_size * 1.25:
            if bold_ratio < 0.6:
                continue

        # For sizes well above body, accept with lower bold threshold
        if bold_ratio > 0.3 or sz >= body_size * 1.3:
            heading_sizes.append(sz)

    heading_sizes.sort(reverse=True)

    # Noise threshold = body_size * 0.75  (catches chart axis labels at 6-9pt)
    body_threshold = round(body_size * 0.75, 1)

    return FontProfile(
        body_size=body_size,
        heading_sizes=heading_sizes,
        body_threshold=body_threshold,
    )


# ---------------------------------------------------------------------------
# Block role classification
# ---------------------------------------------------------------------------

def _is_heading_size(font_size: float, profile: FontProfile, tol: float = 0.3) -> bool:
    """Match a block's font size against the heading hierarchy, with tolerance.

    A block's size is the median across its spans and need not land exactly on
    a value in ``heading_sizes``; exact float membership silently demoted such
    headings to body text.
    """
    return any(abs(font_size - sz) <= tol for sz in profile.heading_sizes)


def _classify_block(
    text: str,
    font_size: float,
    is_bold: bool,
    bbox: tuple[float, float, float, float],
    page_height: float,
    profile: FontProfile,
    repeated_margin_texts: frozenset[str] = frozenset(),
) -> BlockRole:
    """Assign a semantic role to a text block based on font metrics + position."""

    stripped = text.strip()
    if not stripped:
        return "noise"

    # 1. Small-font numeric-only → chart axis noise
    if font_size < profile.body_threshold and _NOISE_RE.match(stripped):
        return "noise"

    # 2. Very small font → likely footnotes or chart labels → noise
    if font_size < profile.body_threshold * 0.85:
        return "noise"

    # 3/4. Running headers and footers.
    #
    # Position alone is not enough: a chapter title sits at the top of its first
    # page and was being discarded as a running header, destroying exactly the
    # headings the splitter depends on.  Only treat margin text as furniture if
    # it actually repeats across pages, or is a bare page number.
    y_top, y_bottom = bbox[1], bbox[3]
    in_top_margin = y_top < page_height * 0.05
    in_bottom_margin = y_bottom > page_height * 0.95

    if (in_top_margin or in_bottom_margin) and len(stripped) < 80:
        if _normalise_margin_text(stripped) in repeated_margin_texts:
            return "page_header" if in_top_margin else "page_footer"
        if _NOISE_RE.match(stripped):  # bare page number / rule
            return "page_header" if in_top_margin else "page_footer"

    # 5. Heading detection via font hierarchy
    if _is_heading_size(font_size, profile):
        # Guard: short numeric-only text at heading font sizes = page numbers, not headings
        if _NOISE_RE.match(stripped) and len(stripped) < 10:
            return "page_footer"
        return "heading"

    # 6. Bold text at body size or slightly above → sub-heading / caption
    if is_bold and font_size >= profile.body_size:
        # Short bold lines are section sub-headings or chart captions
        if len(stripped) < 200:
            # Guard: short numeric-only bold text = page numbers / figure labels
            if _NOISE_RE.match(stripped) and len(stripped) < 10:
                return "noise"
            # Distinguish captions (Chart/Table/Figure/Box) from headings
            if re.match(r"(?i)^(chart|table|figure|box|source|note)\b", stripped):
                return "caption"
            return "heading"

    # 7. Everything else at/near body size → body text
    if font_size >= profile.body_threshold:
        return "body"

    return "noise"


# ---------------------------------------------------------------------------
# Table extraction (pdfplumber)
# ---------------------------------------------------------------------------

def _sort_reading_order(blocks: list[dict], page_width: float) -> list[dict]:
    """Order blocks the way a human reads them: column, then top-to-bottom.

    PyMuPDF returns blocks in the PDF's internal order, which interleaves the
    columns of a two-column layout and scrambles sentences before the LLM ever
    sees them.  Detect a two-column page and sort within each column.
    """
    text_blocks = [b for b in blocks if b.get("type") == 0]
    if len(text_blocks) < 4:
        return blocks

    mid = page_width / 2
    # Two-column only if blocks sit clearly on both sides without straddling.
    left = [b for b in text_blocks if b["bbox"][2] <= mid * 1.05]
    right = [b for b in text_blocks if b["bbox"][0] >= mid * 0.95]
    straddling = len(text_blocks) - len(left) - len(right)

    if len(left) >= 2 and len(right) >= 2 and straddling <= len(text_blocks) * 0.2:
        others = [
            b for b in text_blocks
            if b not in left and b not in right
        ]
        # Full-width blocks (titles, tables) first, then each column in turn.
        return (
            sorted(others, key=lambda b: b["bbox"][1])
            + sorted(left, key=lambda b: b["bbox"][1])
            + sorted(right, key=lambda b: b["bbox"][1])
        )

    return sorted(text_blocks, key=lambda b: (b["bbox"][1], b["bbox"][0]))


def _extract_tables_as_markdown(pdf_bytes: bytes, page_indices: list[int]) -> dict[int, list[str]]:
    """
    Extract tables from specific pages using pdfplumber, rendered as Markdown.
    Returns {page_index: [md_table_1, md_table_2, ...]}.
    """
    result: dict[int, list[str]] = {}

    try:
        with pdfplumber.open(BytesIO(pdf_bytes)) as plumb:
            for pg_idx in page_indices:
                if pg_idx >= len(plumb.pages):
                    continue
                page = plumb.pages[pg_idx]
                tables = page.extract_tables()
                if not tables:
                    continue

                md_tables: list[str] = []
                for table in tables:
                    if not table or not table[0]:
                        continue
                    # Filter out junk tables (single-cell or all empty)
                    non_empty_cells = sum(
                        1 for row in table for cell in row if cell and cell.strip()
                    )
                    if non_empty_cells < 4:
                        continue

                    md = _table_to_markdown(table)
                    if md:
                        md_tables.append(md)

                if md_tables:
                    result[pg_idx] = md_tables
    except Exception:
        pass  # pdfplumber failures should not block the pipeline

    return result


def _table_to_markdown(table: list[list[str | None]]) -> str:
    """Convert a pdfplumber table to a Markdown table string."""
    if not table:
        return ""

    # Clean cells
    cleaned: list[list[str]] = []
    for row in table:
        cleaned.append([
            (cell or "").replace("\n", " ").strip() for cell in row
        ])

    if not cleaned:
        return ""

    n_cols = max(len(r) for r in cleaned)
    # Pad rows to same width
    for r in cleaned:
        while len(r) < n_cols:
            r.append("")

    # Build markdown
    header = cleaned[0]
    lines = ["| " + " | ".join(header) + " |"]
    lines.append("| " + " | ".join(["---"] * n_cols) + " |")
    for row in cleaned[1:]:
        lines.append("| " + " | ".join(row) + " |")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main extraction
# ---------------------------------------------------------------------------

def extract_pages(
    pdf_bytes: bytes,
    *,
    max_pages: int | None = None,
    extract_tables: bool = True,
    sample_pages_for_profile: int = 60,
) -> tuple[list[PageContent], FontProfile]:
    """
    Extract structured page content from a PDF.

    Returns:
        (pages, font_profile) where pages is a list of PageContent objects
        and font_profile is the auto-detected font hierarchy.
    """
    doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")

    # Step 1: Auto-detect font hierarchy
    profile = _detect_font_profile(doc, sample_pages=sample_pages_for_profile)

    # Step 2: Decide which pages to process
    n_pages = len(doc)
    if max_pages is not None:
        n_pages = min(n_pages, max_pages)

    # Step 2b: Identify genuine running headers/footers by repetition, so that
    # one-off margin text (chapter titles) survives as content.
    repeated_margin_texts = _collect_repeated_margin_texts(doc, n_pages)

    # Step 3: Extract tables via pdfplumber (if enabled)
    tables_by_page: dict[int, list[str]] = {}
    if extract_tables:
        all_indices = list(range(n_pages))
        tables_by_page = _extract_tables_as_markdown(pdf_bytes, all_indices)

    # Step 4: Extract text blocks with metadata via PyMuPDF
    pages: list[PageContent] = []
    for pg_idx in range(n_pages):
        page = doc[pg_idx]
        rect = page.rect
        page_content = PageContent(
            page_num=pg_idx + 1,
            width=rect.width,
            height=rect.height,
            tables_md=tables_by_page.get(pg_idx, []),
        )

        raw_blocks = page.get_text("dict", flags=pymupdf.TEXT_PRESERVE_WHITESPACE)["blocks"]
        raw_blocks = _sort_reading_order(raw_blocks, rect.width)

        for blk in raw_blocks:
            if blk["type"] != 0:  # skip image blocks
                continue

            # Merge all spans in the block to get representative text
            texts: list[str] = []
            sizes: list[float] = []
            bold_chars = 0
            total_chars = 0

            for line in blk.get("lines", []):
                line_parts: list[str] = []
                for span in line.get("spans", []):
                    txt = span.get("text", "")
                    line_parts.append(txt)
                    char_count = len(txt.strip())
                    if char_count > 0:
                        sizes.append(span.get("size", 0))
                        if span.get("flags", 0) & 16:
                            bold_chars += char_count
                        total_chars += char_count
                texts.append("".join(line_parts))

            full_text = "\n".join(texts).strip()
            if not full_text:
                continue

            # Representative font size = weighted mode (size carrying most chars)
            if sizes:
                avg_size = round(statistics.median(sizes), 1)
            else:
                avg_size = profile.body_size

            is_bold = bold_chars > total_chars * 0.5 if total_chars > 0 else False
            bbox = tuple(blk["bbox"])

            role = _classify_block(
                full_text, avg_size, is_bold, bbox, rect.height, profile,
                repeated_margin_texts,
            )
            if role == "noise":
                continue

            page_content.blocks.append(TextBlock(
                text=full_text,
                font_size=avg_size,
                is_bold=is_bold,
                role=role,
                bbox=bbox,
            ))

        pages.append(page_content)

    doc.close()
    return pages, profile


# ---------------------------------------------------------------------------
# Convenience: flatten to plain text (backward compat / simple use cases)
# ---------------------------------------------------------------------------

def pdf_bytes_to_text(pdf_bytes: bytes, *, max_pages: int | None = None) -> str:
    """
    High-quality text extraction from a PDF.

    Uses font-aware PyMuPDF extraction with noise filtering and table
    rendering.  Backward-compatible signature for existing call sites.
    """
    pages, _ = extract_pages(pdf_bytes, max_pages=max_pages, extract_tables=False)

    parts: list[str] = []
    for page in pages:
        page_parts: list[str] = [f"[page {page.page_num}]"]
        for blk in page.blocks:
            if blk.role in ("page_header", "page_footer"):
                continue
            page_parts.append(blk.text)
        text = "\n".join(page_parts).strip()
        if text and text != f"[page {page.page_num}]":
            parts.append(text)

    return "\n\n".join(parts)

