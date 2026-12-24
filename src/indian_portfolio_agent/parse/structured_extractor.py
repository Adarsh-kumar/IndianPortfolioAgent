"""
Phase 2 -- Layer 2: LLM Structured Extraction (Batched)

Groups small sections into ~16K-char batches => one LLM call per batch.
Cuts total API calls by ~80% while preserving per-section metadata.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from uuid import uuid4

from indian_portfolio_agent.analysis.axes import (
    LEVER_DIRECTIONS,
    POLICY_LEVERS,
    enrich_record_axes,
    infer_policy_lever,
)
from indian_portfolio_agent.llm import (
    ChatMessage,
    OpenRouterError,
    openrouter_chat_rich,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

EXTRACTION_MODEL = "openai/gpt-oss-120b"
BATCH_TARGET_CHARS = 16_000   # pack sections into batches up to this size
MAX_SINGLE_SECTION = 24_000   # sections larger than this get sub-split
SUB_SECTION_CHARS = 16_000
OVERLAP_CHARS = 1_000
MIN_SECTION_CHARS = 200       # skip tiny noise sections

# A 16K-char batch asked to yield "ALL distinct policies" routinely needs far
# more than 4K tokens of JSON.  The old 4_096 ceiling truncated the response,
# which then failed every parse strategy and was silently recorded as "no
# records" — roughly a third of all batches.  See README / plan notes.
MAX_TOKENS_PER_CALL = 16_000

# How many times a truncated batch may be halved before giving up.
MAX_SPLIT_DEPTH = 3
# Retry budget for a single extraction call (separate from HTTP-level retries).
EXTRACTION_ATTEMPTS = 3

# Page markers embedded in section text by the splitter, e.g. "[page 286]".
_PAGE_MARKER_RE = re.compile(r"\[page\s+(\d+)\]")

# Headings to skip (non-content front/back matter)
_SKIP_HEADING_RE = re.compile(
    r"(?i)(abbreviat|glossary|annex|appendix|acknowledg|foreword|preface|"
    r"table\s+of\s+content|\bcontents\b|list\s+of\s+(table|figure|chart|box)"
    r"|bibliography|references|disclaimer)",
)

# ---------------------------------------------------------------------------
# Schemas  (section_heading added so we can trace records back to source)
# ---------------------------------------------------------------------------

_LEVER_ENUM = " | ".join(POLICY_LEVERS)
_DIRECTION_ENUM = " | ".join(LEVER_DIRECTIONS)

_ECONOMIC_SURVEY_SCHEMA = """\
{
    "records": [
        {
            "section_heading": "string (EXACT heading of the source section)",
            "sector": "string (e.g., Pharma, Agriculture, IT Services, Banking, Infrastructure)",
            "policy_area": "string (specific policy or program name)",
            "policy_lever": "string (one of: capex_outlay | pli_subsidy | import_tariff_qco | export_incentive_fta | regulatory_price_control | gst_taxation | rbi_credit_rates | structural_reform | general)",
            "lever_direction": "string (tailwind | headwind | mixed | neutral)",
            "proposal": "string (what is being proposed or discussed)",
            "challenges_mentioned": "string (obstacles, risks, or concerns noted)",
            "prior_execution_status": "string (any mention of past implementation or results)",
            "key_statistics": "string (relevant numbers, growth rates, market sizes)",
            "context": "string (background reasoning, broader macroeconomic intent)"
        }
    ]
}"""

_NITI_AAYOG_SCHEMA = """\
{
    "records": [
        {
            "section_heading": "string (EXACT heading of the source section)",
            "sector": "string (e.g., Pharma, Agriculture, IT Services, Banking, Infrastructure)",
            "policy_area": "string (specific policy or program name)",
            "policy_lever": "string (one of: capex_outlay | pli_subsidy | import_tariff_qco | export_incentive_fta | regulatory_price_control | gst_taxation | rbi_credit_rates | structural_reform | general)",
            "lever_direction": "string (tailwind | headwind | mixed | neutral)",
            "policy_change_details": "string (what policy changes were made or announced)",
            "on_ground_execution": "string (actual implementation status and outcomes)",
            "bottlenecks": "string (implementation barriers and challenges)",
            "recommendations": "string (suggested improvements or next steps)",
            "context": "string (background reasoning, broader macroeconomic intent)"
        }
    ]
}"""

# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT = (
    "You are a Policy Data Extraction Agent. Extract structured policy records "
    "from Indian government document sections. Extract ONLY factual information "
    "present in the text. Do NOT hallucinate. Use 'N/A' when a field has no "
    "relevant information. Multiple sections may be given in one request -- "
    "include the section_heading field so we can trace each record to its source."
)


def _build_batch_prompt(batch_text: str, doc_type: str) -> str:
    schema = _ECONOMIC_SURVEY_SCHEMA if doc_type == "economic_survey" else _NITI_AAYOG_SCHEMA
    return (
        f"Extract structured policy records from the following "
        f"{doc_type.replace('_', ' ').title()} sections.\n\n"
        f"Return STRICT JSON matching this schema:\n{schema}\n\n"
        "Rules:\n"
        "- Extract ALL distinct policies, programs, or initiatives mentioned.\n"
        "- Each record should cover one specific policy/program.\n"
        "- Use specific sector names that map to Indian equity sectors.\n"
        f"- Tag policy_lever from: {_LEVER_ENUM}.\n"
        f"- Tag lever_direction from: {_DIRECTION_ENUM} (sector business impact).\n"
        "- section_heading MUST match one of the === SECTION: headings below.\n"
        "- If a section has no policy content, simply omit records for it.\n"
        "- Return ONLY valid JSON, no markdown formatting.\n\n"
        f"DOCUMENT SECTIONS:\n{batch_text}"
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def should_skip_section(section: dict) -> bool:
    """Return True if this section should be skipped (non-content).

    Checks every heading the section carries.  After small-section merging a
    section's own heading comes from its successor, so an annex or glossary
    folded into it is only visible via ``merged_headings``.
    """
    if section.get("char_count", 0) < MIN_SECTION_CHARS:
        return True

    headings = [section.get("heading", "")]
    headings.extend(section.get("merged_headings", []))
    return any(h and _SKIP_HEADING_RE.search(h) for h in headings)


def _split_large_text(
    text: str,
    heading: str,
    *,
    window: int = SUB_SECTION_CHARS,
) -> list[str]:
    """Window an oversized section into overlapping, individually-labelled parts.

    Every part is prefixed with its ``=== SECTION: ... ===`` header.  Without
    this the model only sees the heading on the first window, cannot emit a
    matching ``section_heading`` for the rest, and those records fall back to
    the first section in the batch — corrupting page and heading attribution.
    """
    header = f"=== SECTION: {heading} ===\n"
    budget = max(window - len(header), 1_000)

    if len(text) + len(header) <= window:
        return [header + text]

    parts: list[str] = []
    i = 0
    stride = max(budget - OVERLAP_CHARS, 1)
    while i < len(text):
        parts.append(header + text[i:i + budget])
        i += stride
    return parts


@dataclass(frozen=True)
class ParsedRecords:
    """Outcome of parsing one LLM extraction response.

    ``ok`` distinguishes "the model legitimately found nothing" from "we could
    not read the answer".  Collapsing those two into an empty list is what made
    the original data loss invisible.
    """
    records: list[dict] = field(default_factory=list)
    ok: bool = True
    truncated: bool = False


def _salvage_records(raw: str) -> list[dict]:
    """Recover complete objects from a truncated ``records`` array.

    Walks the array counting brace depth (ignoring braces inside strings) and
    json-decodes each balanced ``{...}`` chunk, discarding the final partial one.
    """
    start = raw.find('"records"')
    if start == -1:
        return []
    bracket = raw.find("[", start)
    if bracket == -1:
        return []

    records: list[dict] = []
    depth = 0
    obj_start = -1
    in_string = False
    escaped = False

    for i in range(bracket + 1, len(raw)):
        ch = raw[i]
        if escaped:
            escaped = False
            continue
        if ch == "\\":
            escaped = True
            continue
        if ch == '"':
            in_string = not in_string
            continue
        if in_string:
            continue

        if ch == "{":
            if depth == 0:
                obj_start = i
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0 and obj_start >= 0:
                try:
                    obj = json.loads(raw[obj_start:i + 1])
                except json.JSONDecodeError:
                    pass
                else:
                    if isinstance(obj, dict):
                        records.append(obj)
                obj_start = -1
            elif depth < 0:
                break  # closed the array
        elif ch == "]" and depth == 0:
            break

    return records


def _parse_llm_json(raw: str, *, truncated: bool = False) -> ParsedRecords:
    """Robustly parse JSON from LLM output.

    Returns ``ok=False`` when nothing could be read, so the caller can retry or
    refuse to checkpoint the batch instead of recording a silent zero.
    """
    raw = raw.strip()
    if not raw:
        return ParsedRecords(records=[], ok=False, truncated=truncated)

    def _records_of(obj: object) -> list[dict] | None:
        if isinstance(obj, dict):
            recs = obj.get("records")
            if isinstance(recs, list):
                return [r for r in recs if isinstance(r, dict)]
            return None
        if isinstance(obj, list):
            return [r for r in obj if isinstance(r, dict)]
        return None

    # 1. Direct parse
    # 2. Markdown code fences
    # 3. First { ... } block
    candidates: list[str] = [raw]
    fence_match = re.search(r"```(?:json)?\s*\n?(.*?)\n?```", raw, re.DOTALL)
    if fence_match:
        candidates.append(fence_match.group(1).strip())
    brace_match = re.search(r"\{.*\}", raw, re.DOTALL)
    if brace_match:
        candidates.append(brace_match.group(0))

    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        records = _records_of(parsed)
        if records is not None:
            return ParsedRecords(records=records, ok=True, truncated=truncated)

    # 4. Salvage whatever complete objects survive in a truncated array.
    salvaged = _salvage_records(raw)
    if salvaged:
        # Partial data recovered — still flag it so the caller re-runs the rest.
        return ParsedRecords(records=salvaged, ok=not truncated, truncated=truncated)

    return ParsedRecords(records=[], ok=False, truncated=truncated)


# ---------------------------------------------------------------------------
# Batching logic
# ---------------------------------------------------------------------------

def _formatted_size(sec: dict) -> int:
    """Size a section as the LLM will actually see it, header included."""
    heading = sec.get("heading", "Untitled")
    text = sec.get("raw_text", "")
    return len(f"=== SECTION: {heading} ===\n{text}") + 2  # +2 for the joiner


def build_batches(
    sections: list[dict],
    target_chars: int = BATCH_TARGET_CHARS,
) -> list[list[dict]]:
    """
    Pack content sections into batches of ~target_chars.
    Large sections (>target_chars) go into their own single-section batch.

    Sizing uses the *formatted* length (``=== SECTION: ... ===`` headers
    included) rather than raw ``char_count``, so batches stop silently
    overflowing the prompt budget by the width of their headers.
    """
    batches: list[list[dict]] = []
    current_batch: list[dict] = []
    current_size = 0

    for sec in sections:
        sec_size = _formatted_size(sec)
        if current_batch and current_size + sec_size > target_chars:
            batches.append(current_batch)
            current_batch = []
            current_size = 0
        current_batch.append(sec)
        current_size += sec_size

    if current_batch:
        batches.append(current_batch)
    return batches


def _format_batch_text(batch: list[dict]) -> str:
    """Format multiple sections into a single text block for the LLM."""
    parts: list[str] = []
    for sec in batch:
        heading = sec.get("heading", "Untitled")
        text = sec.get("raw_text", "")
        parts.append(f"=== SECTION: {heading} ===\n{text}")
    return "\n\n".join(parts)


# ---------------------------------------------------------------------------
# Core extraction -- one LLM call per batch
# ---------------------------------------------------------------------------

def _call_extraction_llm(batch_text: str, doc_type: str) -> ParsedRecords:
    """Call the LLM for one prompt's worth of sections.

    Transport-level retries (429/5xx/timeout) happen inside the OpenRouter
    client; this layer retries only unreadable responses.
    """
    user_prompt = _build_batch_prompt(batch_text, doc_type)

    last_error: str = ""
    for attempt in range(EXTRACTION_ATTEMPTS):
        try:
            response = openrouter_chat_rich(
                [
                    ChatMessage(role="system", content=_SYSTEM_PROMPT),
                    ChatMessage(role="user", content=user_prompt),
                ],
                model=EXTRACTION_MODEL,
                max_tokens=MAX_TOKENS_PER_CALL,
                temperature=0.1,
                timeout_s=180,
                json_mode=True,
            )
        except OpenRouterError as e:
            # Includes OpenRouterRetryableError, i.e. the HTTP retries are
            # already exhausted.  Report failure — never a silent empty list.
            last_error = str(e)
            print(f"  [WARN] Extraction call failed: {last_error}")
            return ParsedRecords(records=[], ok=False)

        parsed = _parse_llm_json(response.content, truncated=response.was_truncated)

        if parsed.truncated:
            # Caller decides how to split; retrying the same prompt won't help.
            return parsed
        if parsed.ok:
            return parsed

        last_error = f"unparseable response ({len(response.content)} chars)"
        if attempt < EXTRACTION_ATTEMPTS - 1:
            continue

    print(f"  [WARN] Batch extraction failed after {EXTRACTION_ATTEMPTS} attempts: {last_error}")
    return ParsedRecords(records=[], ok=False)


def _extract_sections(
    sections: list[dict],
    doc_type: str,
    depth: int = 0,
) -> tuple[list[dict], bool]:
    """Extract from a list of sections, halving the work on truncation.

    Returns ``(records, ok)``.  ``ok`` is False if any part of this subtree
    failed, so the caller can decline to checkpoint those sections.
    """
    if not sections:
        return [], True

    def _window_single(section: dict, window: int) -> tuple[list[dict], bool]:
        heading = section.get("heading", "Untitled")
        records: list[dict] = []
        ok = True
        for part in _split_large_text(section.get("raw_text", ""), heading, window=window):
            sub = _call_extraction_llm(part, doc_type)
            records.extend(sub.records)
            ok = ok and sub.ok and not sub.truncated
        return records, ok

    # A single oversized section must be windowed before it can be sent at all.
    if len(sections) == 1:
        if _formatted_size(sections[0]) > MAX_SINGLE_SECTION:
            return _window_single(sections[0], SUB_SECTION_CHARS)

    parsed = _call_extraction_llm(_format_batch_text(sections), doc_type)

    if parsed.truncated and depth < MAX_SPLIT_DEPTH:
        # The answer hit the token ceiling.  Halve the input and redo both
        # halves rather than accepting a partial result.
        if len(sections) > 1:
            mid = len(sections) // 2
            left, ok_left = _extract_sections(sections[:mid], doc_type, depth + 1)
            right, ok_right = _extract_sections(sections[mid:], doc_type, depth + 1)
            return left + right, ok_left and ok_right
        return _window_single(sections[0], SUB_SECTION_CHARS // 2)

    return parsed.records, parsed.ok and not parsed.truncated


@dataclass(frozen=True)
class BatchResult:
    """Records extracted from one batch, plus whether extraction succeeded."""
    records: list[dict] = field(default_factory=list)
    ok: bool = True


def extract_batch(batch: list[dict], doc_type: str) -> BatchResult:
    """
    Extract structured records from a batch of sections.

    Returns enriched records with metadata and record IDs, alongside an ``ok``
    flag.  When ``ok`` is False the caller must NOT mark these sections
    complete — that is precisely how the original pipeline lost ~32% of its
    batches.
    """
    # heading -> section lookup for metadata tagging
    heading_to_sec: dict[str, dict] = {}
    for sec in batch:
        heading_to_sec[sec.get("heading", "")] = sec

    all_records, ok = _extract_sections(batch, doc_type)

    # Enrich records with metadata
    enriched: list[dict] = []
    for r in all_records:
        source_heading = r.pop("section_heading", "")
        matched_sec = heading_to_sec.get(source_heading)
        if not matched_sec:
            # Fuzzy: substring match
            for h, sec in heading_to_sec.items():
                if source_heading and source_heading.lower() in h.lower():
                    matched_sec = sec
                    source_heading = h
                    break
            if not matched_sec:
                matched_sec = batch[0]
                source_heading = matched_sec.get("heading", "")

        r["record_id"] = f"REC-{uuid4().hex[:10]}"
        r["doc_id"] = matched_sec.get("doc_id", "unknown")
        r["doc_type"] = doc_type
        r["year"] = matched_sec.get("year")
        r["source_heading"] = source_heading
        r["source_pages"] = narrow_page_range(r, matched_sec)
        r = enrich_record_axes(r)
        enriched.append(r)

    return BatchResult(records=dedupe_records(enriched), ok=ok)


def narrow_page_range(record: dict, section: dict) -> list[int]:
    """Tighten a record's page range using the ``[page N]`` markers in the text.

    A record inherits its section's full span by default, which for a merged
    section can be 50 pages wide.  When the record quotes text we can locate,
    attribute it to the pages actually spanned by that quote instead.
    """
    section_range = section.get("page_range", []) or []
    raw_text = section.get("raw_text", "")
    if not raw_text or not section_range:
        return list(section_range)

    # Longest distinctive field we can try to locate in the source text.
    probe = max(
        (str(record.get(f, "")) for f in ("key_statistics", "proposal",
                                          "policy_change_details", "on_ground_execution")),
        key=len,
        default="",
    )
    probe = probe.strip()
    if len(probe) < 25 or probe.upper() == "N/A":
        return list(section_range)

    # Match on a distinctive fragment; the LLM paraphrases, so use a prefix.
    fragment = probe[:40]
    pos = raw_text.find(fragment)
    if pos == -1:
        return list(section_range)

    pages = [int(m.group(1)) for m in _PAGE_MARKER_RE.finditer(raw_text, 0, pos + len(fragment))]
    if not pages:
        return list(section_range)

    # The page in force at the quote, through to the next marker after it.
    start_page = pages[-1]
    after = _PAGE_MARKER_RE.search(raw_text, pos + len(fragment))
    end_page = int(after.group(1)) if after else start_page
    return [min(start_page, end_page), max(start_page, end_page)]


def dedupe_records(records: list[dict]) -> list[dict]:
    """Drop exact duplicates.

    Keyed on sector + policy_area + source section + the substance of the
    record.  The original key was ``(sector, policy_area, year)``, but ``year``
    is constant within a document, so two genuinely different policies sharing
    a policy_area were silently discarded.
    """
    _CONTENT_FIELDS = (
        "proposal", "context", "key_statistics", "challenges_mentioned",
        "prior_execution_status", "policy_change_details", "on_ground_execution",
        "bottlenecks", "recommendations",
    )
    seen: set[tuple] = set()
    deduped: list[dict] = []
    for r in records:
        key = (
            r.get("sector", "").lower().strip(),
            r.get("policy_area", "").lower().strip(),
            # Provenance is part of the identity: the same policy described in
            # two different sections carries two distinct citations, and
            # collapsing them would silently discard one of them.
            r.get("source_heading", ""),
            tuple(str(r.get(f, "")).lower().strip() for f in _CONTENT_FIELDS),
        )
        if key not in seen:
            seen.add(key)
            deduped.append(r)
    return deduped


# ---------------------------------------------------------------------------
# Legacy single-section API (backward compat)
# ---------------------------------------------------------------------------

def extract_records(section: dict, doc_type: str) -> list[dict]:
    """Extract records from a single section (delegates to batch of 1)."""
    if should_skip_section(section):
        return []
    return extract_batch([section], doc_type).records


# ---------------------------------------------------------------------------
# Embedding text builder
# ---------------------------------------------------------------------------

def build_embed_text(record: dict) -> str:
    """Build a policy-focused string for vector search.

    Combines:
      - canonical sector + year  (filterable header)
      - policy_area              (topic label)
      - proposal                 (what changed)
      - context                  (why / background rationale)

    The remaining fields (stats, execution, challenges) stay in
    ``full_record`` metadata and are passed to the reasoning LLM
    *after* retrieval.
    """
    from indian_portfolio_agent.store.sector_map import canonical_sector

    raw_sector = record.get("sector", "Unknown")
    canon = canonical_sector(raw_sector)
    year = record.get("year", "?")
    lever = infer_policy_lever(record)

    parts = [
        f"[{canon} | {year} | {lever}]",
        record.get("policy_area", ""),
        record.get("proposal", record.get("policy_change_details", "")),
        record.get("context", ""),
    ]

    return "\n".join(p for p in parts if p)
