"""
Offline PolicyClaim compiler & YAML deduplication store (Step 2).

Uses an LLM strictly as a typed JSON compiler over 1-3 page official releases
(PIB/RBI/SEBI), verifying every extracted claim has a canonical sector, valid
mechanism/role/commitment stage, and a verbatim substring quote from the source.
"""
from __future__ import annotations

import json
import logging
import re
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import yaml

from indian_portfolio_agent.acquire.sources.policy_releases import PolicyReleaseDoc
from indian_portfolio_agent.analysis.policy_claims import (
    POLICY_MECHANISMS,
    TIME_HORIZONS,
    VALUE_CHAIN_ROLES,
    PolicyClaim,
    load_policy_claims,
    validate_policy_claim,
)
from indian_portfolio_agent.store.sector_map import (
    UNMAPPED_SECTOR,
    all_canonical_sectors,
    canonical_sector,
)

log = logging.getLogger(__name__)

# (messages, model) -> raw JSON string; injected cleanly in unit tests
ChatFn = Callable[[list[dict[str, str]], str], str]

_SYSTEM_PROMPT = """\
You are a strict financial-policy claim compiler. Read an official Indian regulatory or
policy release and extract ONLY concrete equity-relevant claims as STRICT JSON:
{
  "claims": [
    {
      "claim_id": "<short-unique-id>",
      "sector": "<exact canonical sector string>",
      "sub_theme": "<short snake_case sub-theme>",
      "value_chain_role": "all | upstream_producer | downstream_user | exporter | domestic_platform",
      "mechanism": "<one valid mechanism>",
      "commitment_stage": 1 | 2 | 3 | 4,
      "direction": "tailwind | headwind | mixed | neutral",
      "magnitude_note": "<concise numeric/scope summary>",
      "affected_clusters": ["china_supply | us_export | govt_capex | rate_credit | domestic_consumption | regulatory_sensitive"],
      "time_horizon": "cyclical_6_18m | medium_1_3y | structural_3_10y",
      "valid_until": "<YYYY-MM-DD or empty string>",
      "exact_quote": "<verbatim sentence/phrase copied from the release text>"
    }
  ]
}
Rules:
- Extract at most 4 highest-impact claims per release.
- If the release has NO direct investable sector impact (e.g. routine appointments, holiday lists, procedural tenders), return {"claims": []}.
- Split upstream vs downstream impacts into separate claims when tariffs/duties help producers while hurting users.
- NEVER fabricate quotes or numbers; exact_quote MUST appear verbatim in the source text.
"""


def _default_chat(messages: list[dict[str, str]], model: str) -> str:
    from indian_portfolio_agent.config import get_settings
    from indian_portfolio_agent.llm import ChatMessage, openrouter_chat

    resolved_model = model or get_settings().openrouter_model
    return openrouter_chat(
        [ChatMessage(role=m["role"], content=m["content"]) for m in messages],
        model=resolved_model,
        temperature=0.0,
        max_tokens=3200,
        json_mode=True,
    )


def _strip_json_fences(raw: str) -> str:
    text = raw.strip()
    if text.startswith("```"):
        parts = text.split("\n", 1)
        text = parts[1] if len(parts) > 1 else ""
        if text.endswith("```"):
            text = text[:-3]
    return text.strip()


def _norm_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def _quote_in_text(quote: str, source_text: str) -> bool:
    q = _norm_ws(quote)
    s = _norm_ws(source_text)
    return bool(q) and len(q) >= 12 and q in s


def compile_release_to_claims(
    doc: PolicyReleaseDoc,
    *,
    chat_fn: ChatFn | None = None,
    model: str = "openai/gpt-4.1-mini",
    verify_quote: bool = True,
) -> list[PolicyClaim]:
    """Compile one short official release into validated, cited ``PolicyClaim`` records."""
    sectors = all_canonical_sectors()
    user_prompt = (
        f"Canonical Sectors:\n{', '.join(sectors)}\n\n"
        f"Valid Mechanisms:\n{', '.join(POLICY_MECHANISMS)}\n\n"
        f"Valid Value-Chain Roles:\n{', '.join(VALUE_CHAIN_ROLES)}\n\n"
        f"Valid Time Horizons:\n{', '.join(TIME_HORIZONS)}\n\n"
        f"Document Metadata:\n"
        f"- doc_id: {doc.doc_id}\n- source_type: {doc.source_type}\n"
        f"- published_date: {doc.published_date}\n- ministry_or_dept: {doc.ministry_or_dept}\n"
        f"- title: {doc.title}\n\n"
        f"Release Text:\n{doc.text[:8000]}"
    )
    chat = chat_fn or _default_chat
    try:
        raw = chat(
            [{"role": "system", "content": _SYSTEM_PROMPT}, {"role": "user", "content": user_prompt}],
            model,
        )
        parsed = json.loads(_strip_json_fences(raw))
        raw_claims = parsed.get("claims", []) if isinstance(parsed, dict) else []
    except Exception as exc:
        log.warning("Policy claim compilation failed for %s: %s", doc.doc_id, exc)
        return []

    doc_prefix = re.sub(r"[^a-z0-9]+", "-", doc.doc_id.lower()).strip("-")
    accepted: list[PolicyClaim] = []
    for i, item in enumerate(raw_claims):
        if not isinstance(item, dict):
            continue
        sec = canonical_sector(str(item.get("sector") or ""))
        if sec == UNMAPPED_SECTOR:
            continue
        quote = str(item.get("exact_quote") or "").strip()
        if verify_quote and not _quote_in_text(quote, doc.text):
            log.info("Rejected unverified quote for %s (%s)", doc.doc_id, sec)
            continue

        raw_cid = str(item.get("claim_id") or f"{sec.lower().replace(' ', '_')}-{i}").strip()
        claim_id = raw_cid if doc_prefix in raw_cid.lower() else f"{doc_prefix}-{raw_cid}"
        enriched = {
            **item,
            "claim_id": claim_id,
            "doc_id": doc.doc_id,
            "source_type": doc.source_type,
            "published_date": str(item.get("published_date") or doc.published_date),
            "sector": sec,
        }
        try:
            accepted.append(validate_policy_claim(enriched))
        except ValueError as exc:
            log.info("Rejected invalid claim from %s: %s", doc.doc_id, exc)
    return accepted


@dataclass(frozen=True)
class ClaimMergeSummary:
    total_claims: int
    added_count: int
    updated_count: int
    dest_path: Path


def merge_and_save_policy_claims(
    new_claims: list[PolicyClaim],
    dest_path: Path,
) -> ClaimMergeSummary:
    """Idempotently merge compiled claims into ``policy_claims.yaml`` preserving existing ones."""
    existing = load_policy_claims(dest_path)
    by_id: dict[str, PolicyClaim] = {c.claim_id: c for c in existing}

    added = 0
    updated = 0
    for c in new_claims:
        if c.claim_id in by_id:
            if by_id[c.claim_id] != c:
                by_id[c.claim_id] = c
                updated += 1
        else:
            by_id[c.claim_id] = c
            added += 1

    ordered = sorted(by_id.values(), key=lambda x: (x.published_date, x.sector, x.claim_id))
    serialized: list[dict[str, Any]] = []
    for c in ordered:
        row = asdict(c)
        row["affected_clusters"] = list(c.affected_clusters)
        serialized.append(row)

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    dest_path.write_text(
        yaml.safe_dump({"claims": serialized}, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    return ClaimMergeSummary(
        total_claims=len(ordered),
        added_count=added,
        updated_count=updated,
        dest_path=dest_path,
    )
