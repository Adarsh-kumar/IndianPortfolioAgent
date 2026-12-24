"""
Company -> canonical sector, so a holding can be joined to the policy analysis.

The sector map the policy engine uses has 35 canonical sectors. Each new company is
classified once by an LLM (name + ISIN in, one sector out) and cached in the
``securities`` table; the user can override any result and an override is never
replaced by a later classification.

This is a stopgap for a proper exchange industry master. It is also why the answer
is validated: a model that invents a sector name gets ``Unmapped``, not a new sector.
"""
from __future__ import annotations

import csv
import json
import logging
from collections.abc import Callable, Iterable
from datetime import UTC, datetime
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session

from indian_portfolio_agent.db.models import Security
from indian_portfolio_agent.store.paths import get_paths
from indian_portfolio_agent.store.sector_map import UNMAPPED_SECTOR, all_canonical_sectors

log = logging.getLogger(__name__)

CLASSIFIER_MODEL = "openai/gpt-4.1-mini"
_BATCH = 40

# (messages-as-dicts, model) -> raw text. Injected in tests; defaults to OpenRouter.
ChatFn = Callable[[list[dict[str, str]], str], str]

_SYSTEM = """\
You classify listed Indian companies into one sector from a fixed list.
Answer with STRICT JSON: {"<ISIN>": "<sector>", ...} covering every ISIN given.
Rules:
- Use each sector string exactly as written in the list; never invent one.
- Choose the sector of the company's main revenue source, not its parent group.
- If nothing fits, use "Unmapped"."""


def _openrouter_chat(messages: list[dict[str, str]], model: str) -> str:
    from indian_portfolio_agent.llm import ChatMessage, openrouter_chat

    return openrouter_chat(
        [ChatMessage(role=m["role"], content=m["content"]) for m in messages],
        model=model, temperature=0.0, max_tokens=2500, json_mode=True,
    )


def classify_with_llm(
    companies: list[tuple[str, str]],
    sectors: list[str],
    chat: ChatFn = _openrouter_chat,
) -> dict[str, str]:
    """Classify ``[(isin, name)]``. Anything missing, invalid or failed maps to Unmapped."""
    valid = set(sectors)
    out: dict[str, str] = {}
    for i in range(0, len(companies), _BATCH):
        batch = companies[i : i + _BATCH]
        user = "Sectors:\n" + "\n".join(f"- {s}" for s in sectors) + "\n\nCompanies:\n" + "\n".join(
            f"{isin} | {name}" for isin, name in batch
        )
        try:
            raw = chat([{"role": "system", "content": _SYSTEM}, {"role": "user", "content": user}],
                       CLASSIFIER_MODEL)
            answer = json.loads(raw)
            if not isinstance(answer, dict):
                raise ValueError("expected a JSON object")
        except Exception as exc:  # network, auth, bad JSON: degrade to Unmapped, never fail an upload
            log.warning("Sector classification failed for %d companies: %s", len(batch), exc)
            answer = {}
        for isin, _name in batch:
            sector = answer.get(isin)
            out[isin] = sector if sector in valid else UNMAPPED_SECTOR
    return out


def load_security_master(path: Path | None = None) -> dict[str, dict[str, str]]:
    """Load optional deterministic ISIN -> {sector, archetype} master CSV."""
    target = path or (get_paths().data_dir / "security_master.csv")
    if not target.exists():
        return {}
    valid = set(all_canonical_sectors()) | {UNMAPPED_SECTOR}
    out: dict[str, dict[str, str]] = {}
    with target.open("r", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            isin = str(row.get("isin") or "").strip().upper()
            sector = str(row.get("canonical_sector") or "").strip()
            if isin and sector in valid:
                out[isin] = {
                    "canonical_sector": sector,
                    "archetype": str(row.get("archetype") or "").strip(),
                    "symbol": str(row.get("symbol") or "").strip().upper(),
                    "name": str(row.get("name") or "").strip(),
                    "nse_industry": str(row.get("nse_industry") or "").strip(),
                    "sub_sector": str(row.get("sub_sector") or "").strip(),
                    "value_chain_role": str(row.get("value_chain_role") or "").strip(),
                }
    return out


def ensure_securities(
    session: Session,
    companies: Iterable[tuple[str, str]],
    chat: ChatFn = _openrouter_chat,
    master_path: Path | None = None,
) -> list[str]:
    """Make sure each (isin, name) has a security row; classify the new ones.

    Checks ``security_master.csv`` deterministically first before calling the LLM.
    Returns the ISINs left ``Unmapped`` so the caller can tell the user.
    """
    companies = list(dict.fromkeys(companies))
    master = load_security_master(master_path)
    existing = {
        s.isin: s
        for s in session.scalars(select(Security).where(Security.isin.in_([c[0] for c in companies])))
    }
    new_llm: list[tuple[str, str]] = []
    for isin, name in companies:
        if isin in existing:
            continue
        if isin in master:
            session.add(Security(
                isin=isin, name=name,
                canonical_sector=master[isin]["canonical_sector"],
                sector_source="master",
            ))
        else:
            new_llm.append((isin, name))

    if new_llm:
        sectors = all_canonical_sectors()
        result = classify_with_llm(new_llm, sectors, chat)
        for isin, name in new_llm:
            session.add(Security(isin=isin, name=name, canonical_sector=result[isin], sector_source="llm"))

    # Retry earlier failures (Unmapped from a model error) but never touch manual/master overrides.
    retry = [(i, n) for i, n in companies
             if i in existing and existing[i].canonical_sector == UNMAPPED_SECTOR
             and existing[i].sector_source == "llm"]
    if retry:
        still_llm: list[tuple[str, str]] = []
        for isin, name in retry:
            if isin in master:
                existing[isin].canonical_sector = master[isin]["canonical_sector"]
                existing[isin].sector_source = "master"
                existing[isin].updated_at = datetime.now(UTC)
            else:
                still_llm.append((isin, name))
        if still_llm:
            result = classify_with_llm(still_llm, all_canonical_sectors(), chat)
            for isin, _ in still_llm:
                if result[isin] != UNMAPPED_SECTOR:
                    existing[isin].canonical_sector = result[isin]
                    existing[isin].updated_at = datetime.now(UTC)

    session.flush()
    return [
        s.isin for s in session.scalars(
            select(Security).where(Security.isin.in_([c[0] for c in companies]))
        ) if s.canonical_sector == UNMAPPED_SECTOR
    ]
