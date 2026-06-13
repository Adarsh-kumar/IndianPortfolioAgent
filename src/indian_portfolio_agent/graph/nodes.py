from __future__ import annotations

import json
from typing import Any

import chromadb

from indian_portfolio_agent.graph.state import ResearchState
from indian_portfolio_agent.llm import ChatMessage, OpenRouterError, openrouter_chat
from indian_portfolio_agent.retrieve.dossier import retrieve_sector_dossier
from indian_portfolio_agent.retrieve.web_research import (
    research_sector,
    research_sector_targeted,
    format_web_research_for_prompt,
)
from indian_portfolio_agent.store import ensure_dirs

# Model used for the investability reasoning step (frontier-class).
REASONING_MODEL = "openai/gpt-4.1"
# Cheap model for gap analysis (planning step).
PLANNING_MODEL = "openai/gpt-4.1-mini"

# Module-level verbose flag — toggled by CLI --verbose
VERBOSE = False

_INVESTABILITY_SYSTEM = """\
You are a senior macro-economic research analyst specialising in the Indian economy.

You will receive TWO context blocks for a single sector:

**SOURCE A — POLICY DOSSIER** (Economic Survey 2022-2026)
Chronological structured records of government policy actions, proposals,
challenges, execution status, and statistics extracted from official documents.
This is your baseline for policy trajectory.

**SOURCE B — WEB RESEARCH** (live data, 2024-2026)
Recent factual findings from authoritative sources — market data, regulatory
actions, scheme execution updates, industry reporting, trade dynamics.
This is your ground-truth cross-check.

Your task is to produce a rigorous INVESTABILITY ASSESSMENT by triangulating
both sources:

1. **Policy Trajectory** — Is government commitment increasing, stable, or fading?
   Look at scheme evolution, budget signals, and whether challenges from earlier
   years got addressed in later years.

2. **Tailwinds** — Concrete policy actions AND real-world developments that
   create sector momentum (cite specific schemes, figures, market data).

3. **Headwinds** — Persistent challenges, execution gaps, regulatory risks,
   pricing pressures, or policy reversals. Cross-check policy intent (Source A)
   against ground reality (Source B).

4. **Investability Rating** — one of:
   STRONG_BUY | BUY | HOLD | CAUTIOUS | AVOID

5. **Confidence** — LOW | MEDIUM | HIGH  (how much evidence supports the rating)

6. **Time Horizon** — NEAR_TERM (1y) | MEDIUM_TERM (1-3y) | LONG_TERM (3-5y)

IMPORTANT:
- Include specific numbers, statistics, and scheme names from BOTH sources.
- Where Source A (policy intent) and Source B (ground truth) conflict, highlight
  the gap and weigh it into your rating.
- Cite source attribution inline (e.g., "per Economic Survey 2025", "per PIB data").

Return STRICT JSON matching this schema exactly:
{
  "sector": "string",
  "policy_trajectory": "string (2-3 sentences with specific evidence)",
  "tailwinds": ["string (specific, with data points)", ...],
  "headwinds": ["string (specific, with data points)", ...],
  "rating": "STRONG_BUY | BUY | HOLD | CAUTIOUS | AVOID",
  "confidence": "LOW | MEDIUM | HIGH",
  "time_horizon": "NEAR_TERM | MEDIUM_TERM | LONG_TERM",
  "rationale": "string (detailed 4-6 sentence investment thesis with evidence)",
  "key_risks": ["string (specific)", ...],
  "data_gaps": ["string (what important data was missing or uncertain)", ...]
}
"""


# ── Gap Analysis Prompt ───────────────────────────────────────────────────

_GAP_ANALYSIS_SYSTEM = """\
You are a research planning assistant for Indian macro-economic analysis.

You will receive a POLICY DOSSIER for one sector, extracted from India's Economic
Survey (2022-2026). Your job is to assess the completeness of this data for making
an investment recommendation, and generate TARGETED web search queries to fill gaps.

Evaluate data completeness across these dimensions:
- market_size: Do we have ₹ figures, growth rates, sector size?
- regulatory_actions: Are price controls, licensing, compliance requirements mentioned?
- execution_status: For schemes/PLI — are outcomes, disbursements, actual results given?
- private_sector_response: Industry perspective, not just govt view?
- global_exposure: Trade data, import/export, tariff risks, FDI?
- recent_developments: Is there 2025-2026 data, or does it stop at older years?

Return STRICT JSON:
{
  "data_confidence": "LOW | MEDIUM | HIGH",
  "reasoning": "1-2 sentence explanation of confidence level",
  "missing_categories": ["category_name", ...],
  "targeted_queries": [
    "Specific search query to fill gap 1 (include sector name, India, year range)",
    "Specific search query to fill gap 2",
    ...
  ]
}

Rules for targeted_queries:
- Maximum 4 queries
- Each query should be a natural-language web search question
- Include the sector name, "India", and "2024-2025" or "2025-2026"
- Focus on what's MISSING, not what's already covered
- Be specific: instead of "market data", ask "Indian pharmaceutical exports value USD 2025"
"""


# ── Gap Analysis Node ─────────────────────────────────────────────────────

def gap_analysis_node(state: ResearchState) -> dict[str, Any]:
    """
    Step 1: For each sector, read the static dossier and identify data gaps.

    Outputs confidence levels and targeted queries for web research.
    """
    sector_universe = state.get("sector_universe", [])
    if not sector_universe:
        return {"warnings": ["No sector universe for gap analysis."]}

    warnings = list(state.get("warnings", []))
    gap_analysis: dict[str, dict] = {}

    paths = ensure_dirs()
    db_path = paths.data_dir / "vector_db"
    client = chromadb.PersistentClient(path=str(db_path))

    try:
        collection = client.get_collection(name="structured_records")
    except Exception:
        warnings.append("No 'structured_records' collection. Run 'ingest reindex' first.")
        return {"gap_analysis": {}, "warnings": warnings}

    for sector in sector_universe:
        print(f"\n{'─'*50}")
        print(f"Gap analysis: {sector}")
        print(f"{'─'*50}")

        dossier_text, records = retrieve_sector_dossier(sector, collection)

        if not records:
            # No static data at all — maximum gaps
            gap_analysis[sector] = {
                "data_confidence": "LOW",
                "reasoning": "No policy records found for this sector.",
                "missing_categories": [
                    "market_size", "regulatory_actions", "execution_status",
                    "private_sector_response", "global_exposure", "recent_developments",
                ],
                "targeted_queries": [
                    f"India {sector} sector government policy schemes 2024-2026",
                    f"India {sector} market size growth rate 2025",
                    f"India {sector} industry challenges regulatory issues 2025",
                ],
            }
            print(f"  -> No records. Confidence: LOW (will use broad queries)")
            continue

        # Ask cheap LLM to assess gaps
        user_prompt = (
            f"Sector: {sector}\n"
            f"Records available: {len(records)} spanning "
            f"{len(set(r.get('year') for r in records))} years\n\n"
            f"--- POLICY DOSSIER ---\n{dossier_text}"
        )

        try:
            content = openrouter_chat(
                messages=[
                    ChatMessage(role="system", content=_GAP_ANALYSIS_SYSTEM),
                    ChatMessage(role="user", content=user_prompt),
                ],
                model=PLANNING_MODEL,
                max_tokens=600,
                json_mode=True,
            )

            # Parse
            result = json.loads(content.strip())
            gap_analysis[sector] = result
            conf = result.get("data_confidence", "?")
            queries = result.get("targeted_queries", [])
            missing = result.get("missing_categories", [])
            print(f"  -> Confidence: {conf} | Gaps: {missing}")
            print(f"  -> Targeted queries: {len(queries)}")

            if VERBOSE:
                print(f"\n{'─'*60}")
                print(f"GAP ANALYSIS FOR: {sector}")
                print(f"{'─'*60}")
                print(f"Confidence: {conf}")
                print(f"Reasoning: {result.get('reasoning', '')}")
                print(f"Missing: {missing}")
                for i, q in enumerate(queries, 1):
                    print(f"  Q{i}: {q}")
                print(f"{'─'*60}")

        except (OpenRouterError, json.JSONDecodeError) as e:
            # Fallback: use generic queries
            warnings.append(f"Gap analysis failed for {sector}: {e}")
            gap_analysis[sector] = {
                "data_confidence": "MEDIUM",
                "reasoning": f"Gap analysis failed ({e}), using generic queries.",
                "missing_categories": [],
                "targeted_queries": [],
            }
            print(f"  -> ERROR: {e} (will use broad fallback)")

    return {"gap_analysis": gap_analysis, "warnings": warnings}


# ── Web Research Node ─────────────────────────────────────────────────────

def web_research_node(state: ResearchState) -> dict[str, Any]:
    """
    Step 2: Run web research for each sector — TARGETED by gap analysis.

    If gap_analysis produced targeted queries, uses those instead of the
    generic broad template. This ensures we search for what's actually missing.
    """
    sector_universe = state.get("sector_universe", [])
    if not sector_universe:
        return {"warnings": ["No sector universe for web research."]}

    warnings = list(state.get("warnings", []))
    gap_analysis = state.get("gap_analysis", {})
    web_research: dict[str, dict] = {}

    for sector in sector_universe:
        print(f"\n{'─'*50}")
        print(f"Web research: {sector}")
        print(f"{'─'*50}")

        # Get targeted queries from gap analysis (if available)
        gaps = gap_analysis.get(sector, {})
        targeted_queries = gaps.get("targeted_queries", [])
        confidence = gaps.get("data_confidence", "MEDIUM")

        try:
            if targeted_queries:
                # Targeted mode — fire gap-specific queries
                print(f"  Mode: TARGETED ({len(targeted_queries)} queries, dossier confidence: {confidence})")
                result = research_sector_targeted(sector, targeted_queries)
            else:
                # Fallback to broad template (no gap analysis available)
                print(f"  Mode: BROAD (no gap queries available)")
                result = research_sector(sector)

            web_research[sector] = {
                "text": format_web_research_for_prompt(result),
                "citations": [
                    {"url": c.url, "title": c.title}
                    for c in result.citations
                ],
                "num_sources": len(result.citations),
                "mode": "targeted" if targeted_queries else "broad",
            }
            print(f"  -> {len(result.citations)} sources, {len(result.research_text)} chars")

            if VERBOSE:
                print(f"\n{'─'*60}")
                print(f"WEB RESEARCH RESULT FOR: {sector}")
                print(f"{'─'*60}")
                print(result.research_text[:2000])
                if len(result.research_text) > 2000:
                    print("...")
                if result.citations:
                    print(f"\nCitations ({len(result.citations)}):")
                    for c in result.citations[:10]:
                        print(f"  • [{c.title}]({c.url})")
                print(f"{'─'*60}")

        except Exception as e:
            warnings.append(f"Web research failed for {sector}: {e}")
            web_research[sector] = {"text": "", "citations": [], "num_sources": 0, "mode": "error"}
            print(f"  -> ERROR: {e}")

    return {"web_research": web_research, "warnings": warnings}


# ── Sector Analysis Node ─────────────────────────────────────────────────

def _analyse_single_sector(
    sector: str,
    collection,
    web_context: str = "",
) -> dict[str, Any] | None:
    """Run investability analysis for one canonical sector with dual context."""
    dossier_text, records = retrieve_sector_dossier(sector, collection)

    if not records:
        return None

    # Build dual-context user prompt
    user_parts = [
        f"Sector: {sector}",
        f"Policy records: {len(records)} data-points across "
        f"{len(set(r.get('year') for r in records))} years.\n",
        "--- SOURCE A: POLICY DOSSIER (Economic Survey) ---\n",
        dossier_text,
    ]

    if web_context:
        user_parts.append("\n--- SOURCE B: WEB RESEARCH (live data) ---\n")
        user_parts.append(web_context)
    else:
        user_parts.append(
            "\n--- SOURCE B: WEB RESEARCH ---\n"
            "No web research available. Base analysis on Source A only.\n"
        )

    user_prompt = "\n".join(user_parts)

    if VERBOSE:
        print(f"\n{'─'*60}")
        print(f"DOSSIER CONTEXT FOR: {sector} ({len(records)} records)")
        print(f"{'─'*60}")
        print(dossier_text[:1500] + ("..." if len(dossier_text) > 1500 else ""))
        if web_context:
            print(f"\n{'─'*60}")
            print(f"WEB CONTEXT ({len(web_context)} chars):")
            print(f"{'─'*60}")
            print(web_context[:1500] + ("..." if len(web_context) > 1500 else ""))
        print(f"\n{'─'*60}")
        print(f"TOTAL PROMPT: system={len(_INVESTABILITY_SYSTEM)} + user={len(user_prompt)} chars")
        print(f"{'─'*60}\n")

    content = openrouter_chat(
        messages=[
            ChatMessage(role="system", content=_INVESTABILITY_SYSTEM),
            ChatMessage(role="user", content=user_prompt),
        ],
        model=REASONING_MODEL,
        max_tokens=3000,
    )

    if VERBOSE:
        print(f"\nRAW LLM RESPONSE ({len(content)} chars):")
        print(f"{'─'*60}")
        print(content[:1500] + ("..." if len(content) > 1500 else ""))
        print(f"{'─'*60}")

    # Robust JSON parse
    text = content.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1]
        if text.endswith("```"):
            text = text[:-3]

    return json.loads(text)


def sector_analysis_node(state: ResearchState) -> dict[str, Any]:
    """
    Step 2: Per-sector investability analysis with dual context.

    For each sector in sector_universe:
      1. Retrieve chronological dossier from ChromaDB (Source A)
      2. Get web research from state (Source B)
      3. Send both to frontier LLM with investability rubric
      4. Collect structured verdict
    """
    sector_universe = state.get("sector_universe")
    if not sector_universe:
        return {"warnings": ["No sector universe provided."]}

    warnings = list(state.get("warnings", []))
    web_research = state.get("web_research", {})

    paths = ensure_dirs()
    db_path = paths.data_dir / "vector_db"
    client = chromadb.PersistentClient(path=str(db_path))

    try:
        collection = client.get_collection(name="structured_records")
        print(f"\nChromaDB: {collection.count()} records")
    except Exception:
        warnings.append("No 'structured_records' collection. Run 'ingest reindex' first.")
        return {"sector_deep_dives": {}, "warnings": warnings}

    sector_deep_dives: dict[str, dict] = {}

    for sector in sector_universe:
        print(f"\n{'='*50}")
        print(f"Analysing: {sector}")
        print(f"{'='*50}")

        # Get web research context for this sector
        wr = web_research.get(sector, {})
        web_text = wr.get("text", "")
        web_sources = wr.get("num_sources", 0)
        if web_text:
            print(f"  Web context: {web_sources} sources, {len(web_text)} chars")

        try:
            result = _analyse_single_sector(sector, collection, web_context=web_text)
            if result:
                # Attach web citations to the result
                if wr.get("citations"):
                    result["web_citations"] = wr["citations"]
                sector_deep_dives[sector] = result
                rating = result.get("rating", "?")
                conf = result.get("confidence", "?")
                print(f"  -> {rating} (confidence: {conf})")
            else:
                warnings.append(f"No records found for sector: {sector}")
                print(f"  -> SKIP (no records)")
        except OpenRouterError as e:
            warnings.append(f"LLM failed for {sector}: {e}")
            print(f"  -> ERROR: {e}")
        except json.JSONDecodeError as e:
            warnings.append(f"Bad JSON from LLM for {sector}: {e}")
            print(f"  -> JSON ERROR: {e}")

    return {"sector_deep_dives": sector_deep_dives, "warnings": warnings}


def report_node(state: ResearchState) -> dict[str, Any]:
    """
    Generate a JSON report artifact with all analysis results.
    """
    paths = ensure_dirs()
    run_id = state["run_id"]
    out_path = paths.outputs_dir / f"{run_id}.json"

    artifact = {
        "run_id": run_id,
        "as_of_date": state["as_of_date"],
        "sector_universe": state.get("sector_universe", []),
        "gap_analysis": {
            sector: {
                "data_confidence": ga.get("data_confidence", "?"),
                "missing_categories": ga.get("missing_categories", []),
                "targeted_queries": ga.get("targeted_queries", []),
            }
            for sector, ga in state.get("gap_analysis", {}).items()
        },
        "web_research_summary": {
            sector: {
                "num_sources": wr.get("num_sources", 0),
                "mode": wr.get("mode", "broad"),
                "citations": wr.get("citations", []),
            }
            for sector, wr in state.get("web_research", {}).items()
        },
        "sector_deep_dives": state.get("sector_deep_dives", {}),
        "warnings": state.get("warnings", []),
        "open_questions": state.get("open_questions", []),
        "errors": state.get("errors", []),
    }

    out_path.write_text(json.dumps(artifact, indent=2), encoding="utf-8")
    print(f"\nReport saved: {out_path}")

    return {"report_artifacts": {"json_path": str(out_path)}}