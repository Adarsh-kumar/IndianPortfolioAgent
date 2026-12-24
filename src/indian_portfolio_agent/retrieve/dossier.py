"""
Retrieval layer: fetch structured records from ChromaDB by canonical sector
and assemble a chronological dossier for the reasoning LLM.

Retrieval is hybrid:

  1. A metadata filter on ``canonical_sector`` (and optionally ``year``)
     defines the candidate set — this is an exact database query, not a
     similarity guess, so no record from the sector can be missed.
  2. When that set is larger than the prompt budget, the vector index ranks
     within it and the dossier keeps the most relevant records, with a
     per-year floor so the policy trajectory stays visible across all years.

Step 2 is why records are embedded at all; without it the index is dead weight
and large sectors overflow the prompt (Banking & Finance alone rendered ~233K
characters, roughly 58K tokens).
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict

from indian_portfolio_agent.analysis.axes import enrich_record_axes, infer_policy_lever

# Prompt budget for the rendered dossier.  Large enough for a rich trajectory,
# small enough to leave room for web research and the model's own answer.
MAX_DOSSIER_CHARS = 60_000

# Records guaranteed per year before the remaining budget is filled by rank,
# so a heavily-documented year cannot crowd out the others entirely.
MIN_RECORDS_PER_YEAR = 4


def _default_query(sector: str) -> str:
    """The ranking query: what the investability analysis actually needs."""
    return (
        f"{sector} policy execution status, scheme outlay and disbursement, "
        f"import export tariffs QCO duties, regulatory pricing rules, "
        f"credit rates, market size and growth, bottlenecks and challenges"
    )


def _format_record(r: dict) -> str:
    """Render one record as dossier lines."""
    r = enrich_record_axes(r)
    lines: list[str] = []
    area = r.get("policy_area", "General")
    doc_type = r.get("doc_type", "policy")
    lever = r["policy_lever"]
    direction = r["lever_direction"]
    proposal = r.get("proposal", r.get("policy_change_details", "N/A"))
    lines.append(f"  [{area} | {doc_type} | {lever} ({direction})]: {proposal}")

    for label, value in (
        ("Context", r.get("context", "")),
        ("Challenges", r.get("challenges_mentioned", r.get("bottlenecks", ""))),
        ("Execution", r.get("prior_execution_status", r.get("on_ground_execution", ""))),
        ("Statistics", r.get("key_statistics", "")),
        ("Recommendations", r.get("recommendations", "")),
    ):
        if value and value != "N/A":
            lines.append(f"    {label}: {value}")

    return "\n".join(lines)


def _evidence_score(r: dict) -> int:
    """Prefer records carrying hard evidence when breaking ties."""
    score = 0
    for field in ("key_statistics", "prior_execution_status", "on_ground_execution"):
        value = r.get(field, "")
        if value and value != "N/A":
            score += 1
    return score


def _rank_by_relevance(
    sector: str,
    collection,
    where_filter: dict,
    n_results: int,
    query: str | None,
) -> dict[str, int]:
    """Rank records within the sector using the vector index.

    Returns ``{record_id: rank}`` (lower is more relevant).  An empty dict
    means ranking was unavailable, and the caller falls back to recency.
    """
    try:
        results = collection.query(
            query_texts=[query or _default_query(sector)],
            where=where_filter,
            n_results=n_results,
            include=[],  # ids are always returned; we only need the ordering
        )
    except Exception:
        return {}

    ids = (results.get("ids") or [[]])[0]
    return {rid: rank for rank, rid in enumerate(ids)}


def retrieve_sector_dossier(
    sector: str,
    collection,
    *,
    years: list[int] | None = None,
    max_chars: int = MAX_DOSSIER_CHARS,
    query: str | None = None,
) -> tuple[str, list[dict]]:
    """
    Build a chronological dossier for a canonical sector.

    Args:
        sector: Canonical sector name (e.g. "Healthcare").
        collection: ChromaDB collection with structured_records.
        years: Optional year filter. Defaults to all years.
        max_chars: Prompt budget for the rendered dossier.
        query: Override the relevance-ranking query.

    Returns:
        (formatted_dossier_text, raw_records)
        - formatted text goes into the LLM prompt
        - raw records are the ones actually included, chronologically ordered
    """
    # --- 1. Retrieve by canonical_sector metadata ---
    where_filter: dict = {"canonical_sector": {"$eq": sector}}
    if years:
        where_filter = {
            "$and": [
                {"canonical_sector": {"$eq": sector}},
                {"year": {"$in": years}},
            ]
        }

    empty = f"=== SECTOR: {sector} ===\n\nNo records found.\n"

    try:
        results = collection.get(where=where_filter, include=["metadatas"])
    except Exception:
        return empty, []

    if not results or not results.get("metadatas"):
        return empty, []

    # --- 2. Parse full_record from metadata ---
    ids = results.get("ids") or []
    records: list[dict] = []
    for i, m in enumerate(results["metadatas"]):
        raw = m.get("full_record", "{}")
        try:
            record = json.loads(raw)
        except (json.JSONDecodeError, TypeError):
            continue
        # Keep the Chroma id so a relevance ranking can be joined back on.
        record.setdefault("record_id", ids[i] if i < len(ids) else "")
        records.append(record)

    if not records:
        return empty, []

    total_records = len(records)

    # --- 3. Fit to the prompt budget ---
    records, truncated = _fit_to_budget(
        sector, collection, where_filter, records, max_chars, query
    )

    # --- 4. Sort: year ASC → doc_type (economic_survey first) ---
    records.sort(
        key=lambda r: (
            r.get("year") or 0,
            0 if r.get("doc_type") == "economic_survey" else 1,
        )
    )

    # --- 5. Group by year for chronological reading ---
    by_year: dict[int, list[dict]] = defaultdict(list)
    for r in records:
        by_year[r.get("year") or 0].append(r)

    # --- 6. Format as chronological dossier ---
    lever_counts = Counter(infer_policy_lever(r) for r in records)
    lever_summary = ", ".join(f"{k}: {v}" for k, v in lever_counts.most_common())
    header = f"=== SECTOR: {sector} ({len(records)} records, {len(by_year)} years) ==="
    if lever_summary:
        header += f"\nPolicy levers: {lever_summary}"
    if truncated:
        header += (
            f"\n[NOTE: {total_records} records exist for this sector; showing the "
            f"{len(records)} most relevant, with every year represented. "
            f"Absence of a detail below does not mean it is absent from the source.]"
        )
    lines = [header + "\n"]

    for year in sorted(by_year):
        lines.append(f"\n── {year} ──")
        for r in by_year[year]:
            lines.append(_format_record(r))

    return "\n".join(lines), records


def _fit_to_budget(
    sector: str,
    collection,
    where_filter: dict,
    records: list[dict],
    max_chars: int,
    query: str | None,
) -> tuple[list[dict], bool]:
    """Select the records that fit the prompt budget. Returns (records, truncated)."""
    sizes = {id(r): len(_format_record(r)) + 1 for r in records}
    total = sum(sizes.values())
    if total <= max_chars:
        return records, False

    # Rank within the sector using the vector index.
    ranks = _rank_by_relevance(
        sector, collection, where_filter, n_results=len(records), query=query
    )

    def sort_key(r: dict) -> tuple:
        # Unranked records sort last; richer evidence breaks ties.
        return (
            ranks.get(r.get("record_id", ""), len(records)),
            -_evidence_score(r),
        )

    by_year: dict[int, list[dict]] = defaultdict(list)
    for r in records:
        by_year[r.get("year") or 0].append(r)
    for year_records in by_year.values():
        year_records.sort(key=sort_key)

    selected: list[dict] = []
    used = 0

    # Pass 1: guarantee a floor for every year, so the trajectory survives.
    for year in sorted(by_year):
        for r in by_year[year][:MIN_RECORDS_PER_YEAR]:
            cost = sizes[id(r)]
            if used + cost > max_chars:
                break
            selected.append(r)
            used += cost

    # Pass 2: fill the remaining budget by global relevance.
    chosen = {id(r) for r in selected}
    for r in sorted(records, key=sort_key):
        if id(r) in chosen:
            continue
        cost = sizes[id(r)]
        if used + cost > max_chars:
            continue
        selected.append(r)
        chosen.add(id(r))
        used += cost

    return selected, True
