"""
Phase 2 -- Layer 2: LLM Structured Extraction (Batched)

Groups small sections into ~16K-char batches => one LLM call per batch.
Cuts total API calls by ~80% while preserving per-section metadata.
"""
from __future__ import annotations

import json
import re
import time
from uuid import uuid4

from indian_portfolio_agent.llm import ChatMessage, OpenRouterError, openrouter_chat

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

EXTRACTION_MODEL = "openai/gpt-oss-120b"
BATCH_TARGET_CHARS = 16_000   # pack sections into batches up to this size
MAX_SINGLE_SECTION = 24_000   # sections larger than this get sub-split
SUB_SECTION_CHARS = 16_000
OVERLAP_CHARS = 1_000
MIN_SECTION_CHARS = 200       # skip tiny noise sections
MAX_TOKENS_PER_CALL = 4_096

# Headings to skip (non-content front/back matter)
_SKIP_HEADING_RE = re.compile(
    r"(?i)(abbreviat|glossary|annex|appendix|acknowledg|foreword|preface|"
    r"table\s+of\s+content|\bcontents\b|list\s+of\s+(table|figure|chart|box)"
    r"|bibliography|references|disclaimer)",
)

# ---------------------------------------------------------------------------
# Schemas  (section_heading added so we can trace records back to source)
# ---------------------------------------------------------------------------

_ECONOMIC_SURVEY_SCHEMA = """\
{
    "records": [
        {
            "section_heading": "string (EXACT heading of the source section)",
            "sector": "string (e.g., Pharma, Agriculture, IT Services, Banking, Infrastructure)",
            "policy_area": "string (specific policy or program name)",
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
        "- section_heading MUST match one of the === SECTION: headings below.\n"
        "- If a section has no policy content, simply omit records for it.\n"
        "- Return ONLY valid JSON, no markdown formatting.\n\n"
        f"DOCUMENT SECTIONS:\n{batch_text}"
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def should_skip_section(section: dict) -> bool:
    """Return True if this section should be skipped (non-content)."""
    if section.get("char_count", 0) < MIN_SECTION_CHARS:
        return True
    heading = section.get("heading", "")
    if _SKIP_HEADING_RE.search(heading):
        return True
    return False


def _split_large_text(text: str) -> list[str]:
    """Split text > MAX_SINGLE_SECTION into overlapping sub-parts."""
    if len(text) <= MAX_SINGLE_SECTION:
        return [text]
    parts: list[str] = []
    i = 0
    while i < len(text):
        end = min(i + SUB_SECTION_CHARS, len(text))
        parts.append(text[i:end])
        i += SUB_SECTION_CHARS - OVERLAP_CHARS
    return parts


def _parse_llm_json(raw: str) -> dict:
    """Robustly parse JSON from LLM output."""
    raw = raw.strip()
    if not raw:
        return {"records": []}

    # 1. Direct parse
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass

    # 2. Markdown code fences
    fence_match = re.search(r"```(?:json)?\s*\n?(.*?)\n?```", raw, re.DOTALL)
    if fence_match:
        try:
            return json.loads(fence_match.group(1).strip())
        except json.JSONDecodeError:
            pass

    # 3. First { ... } block
    brace_match = re.search(r"\{.*\}", raw, re.DOTALL)
    if brace_match:
        try:
            return json.loads(brace_match.group(0))
        except json.JSONDecodeError:
            pass

    # 4. Return empty to avoid wasted retries
    return {"records": []}


# ---------------------------------------------------------------------------
# Batching logic
# ---------------------------------------------------------------------------

def build_batches(
    sections: list[dict],
    target_chars: int = BATCH_TARGET_CHARS,
) -> list[list[dict]]:
    """
    Pack content sections into batches of ~target_chars.
    Large sections (>target_chars) go into their own single-section batch.
    """
    batches: list[list[dict]] = []
    current_batch: list[dict] = []
    current_size = 0

    for sec in sections:
        sec_size = sec.get("char_count", 0)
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

def _call_extraction_llm(batch_text: str, doc_type: str, retries: int = 1) -> list[dict]:
    """Call the LLM for a batch of sections, with retries."""
    user_prompt = _build_batch_prompt(batch_text, doc_type)

    for attempt in range(retries + 1):
        try:
            content = openrouter_chat(
                [
                    ChatMessage(role="system", content=_SYSTEM_PROMPT),
                    ChatMessage(role="user", content=user_prompt),
                ],
                model=EXTRACTION_MODEL,
                max_tokens=MAX_TOKENS_PER_CALL,
                temperature=0.1,
                timeout_s=90,
                json_mode=False,
            )
            data = _parse_llm_json(content)
            records = data.get("records", [])
            return [r for r in records if isinstance(r, dict)]

        except (json.JSONDecodeError, OpenRouterError) as e:
            if attempt < retries:
                time.sleep(0.5)
                continue
            print(f"  [WARN] Batch extraction failed after {retries + 1} attempts: {e}")
            return []
        except Exception as e:
            print(f"  [WARN] Unexpected extraction error: {e}")
            return []


def extract_batch(batch: list[dict], doc_type: str) -> list[dict]:
    """
    Extract structured records from a batch of sections.
    Returns enriched records with metadata and record IDs.
    """
    # heading -> section lookup for metadata tagging
    heading_to_sec: dict[str, dict] = {}
    for sec in batch:
        heading_to_sec[sec.get("heading", "")] = sec

    batch_text = _format_batch_text(batch)

    # If total text exceeds limit, fall back to per-section calls
    if len(batch_text) > MAX_SINGLE_SECTION:
        all_records: list[dict] = []
        for sec in batch:
            single_text = _format_batch_text([sec])
            for part in _split_large_text(single_text):
                all_records.extend(_call_extraction_llm(part, doc_type))
    else:
        all_records = _call_extraction_llm(batch_text, doc_type)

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
        r["source_pages"] = matched_sec.get("page_range", [])
        enriched.append(r)

    # Deduplicate by (sector, policy_area, year)
    seen: set[tuple] = set()
    deduped: list[dict] = []
    for r in enriched:
        key = (
            r.get("sector", "").lower().strip(),
            r.get("policy_area", "").lower().strip(),
            r.get("year"),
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
    return extract_batch([section], doc_type)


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

    parts = [
        f"[{canon} | {year}]",
        record.get("policy_area", ""),
        record.get("proposal", record.get("policy_change_details", "")),
        record.get("context", ""),
    ]

    return "\n".join(p for p in parts if p)
