"""
Retrieval layer: fetch structured records from ChromaDB by canonical sector
and assemble a chronological dossier for the reasoning LLM.
"""
from __future__ import annotations

import json
from collections import defaultdict


def retrieve_sector_dossier(
    sector: str,
    collection,
    *,
    years: list[int] | None = None,
) -> tuple[str, list[dict]]:
    """
    Build a chronological dossier for a canonical sector.

    Args:
        sector: Canonical sector name (e.g. "Healthcare").
        collection: ChromaDB collection with structured_records.
        years: Optional year filter. Defaults to all years.

    Returns:
        (formatted_dossier_text, raw_records)
        - formatted text goes into the LLM prompt
        - raw records are available for programmatic use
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

    try:
        results = collection.get(
            where=where_filter,
            include=["metadatas"],
        )
    except Exception:
        return f"=== SECTOR: {sector} ===\n\nNo records found.\n", []

    if not results or not results.get("metadatas"):
        return f"=== SECTOR: {sector} ===\n\nNo records found.\n", []

    # --- 2. Parse full_record from metadata ---
    records: list[dict] = []
    for m in results["metadatas"]:
        raw = m.get("full_record", "{}")
        try:
            records.append(json.loads(raw))
        except (json.JSONDecodeError, TypeError):
            continue

    if not records:
        return f"=== SECTOR: {sector} ===\n\nNo records found.\n", []

    # --- 3. Sort: year ASC → doc_type (economic_survey first) ---
    records.sort(
        key=lambda r: (
            r.get("year") or 0,
            0 if r.get("doc_type") == "economic_survey" else 1,
        )
    )

    # --- 4. Group by year for chronological reading ---
    by_year: dict[int, list[dict]] = defaultdict(list)
    for r in records:
        by_year[r.get("year") or 0].append(r)

    # --- 5. Format as chronological dossier ---
    lines = [f"=== SECTOR: {sector} ({len(records)} records, {len(by_year)} years) ===\n"]

    for year in sorted(by_year):
        lines.append(f"\n── {year} ──")
        for r in by_year[year]:
            area = r.get("policy_area", "General")
            proposal = r.get("proposal", r.get("policy_change_details", "N/A"))
            lines.append(f"  [{area}]: {proposal}")

            context = r.get("context", "")
            if context and context != "N/A":
                lines.append(f"    Context: {context}")

            challenges = r.get("challenges_mentioned", r.get("bottlenecks", ""))
            if challenges and challenges != "N/A":
                lines.append(f"    Challenges: {challenges}")

            execution = r.get("prior_execution_status", r.get("on_ground_execution", ""))
            if execution and execution != "N/A":
                lines.append(f"    Execution: {execution}")

            stats = r.get("key_statistics", "")
            if stats and stats != "N/A":
                lines.append(f"    Statistics: {stats}")

            recs = r.get("recommendations", "")
            if recs and recs != "N/A":
                lines.append(f"    Recommendations: {recs}")

    return "\n".join(lines), records
