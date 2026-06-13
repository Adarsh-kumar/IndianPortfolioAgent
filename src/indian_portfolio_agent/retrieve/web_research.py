"""
Web research layer: uses OpenRouter web-search plugin to gather
real-time ground-truth data for a sector.

This fills the gap between static Economic Survey policy dossiers and
the real world — market figures, regulatory actions, industry reporting.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from indian_portfolio_agent.llm import (
    ChatMessage,
    ChatResponse,
    Citation,
    openrouter_chat_rich,
)

# Model for web research — needs native web-search support.
# OpenAI models get native search; others fall back to Exa.
WEB_RESEARCH_MODEL = "openai/gpt-4.1-mini"

# Authoritative Indian policy/economic sources
_INCLUDE_DOMAINS = [
    "pib.gov.in",        # Press Information Bureau
    "rbi.org.in",        # Reserve Bank of India
    "economictimes.com", # ET
    "livemint.com",      # Mint
    "moneycontrol.com",  # MC
    "icra.in",           # ICRA ratings
    "investindia.gov.in",  # Invest India
    "niti.gov.in",       # NITI Aayog
    "*.gov.in",          # All gov sites
]

_WEB_PLUGIN: dict[str, Any] = {
    "id": "web",
    "max_results": 10,
    "include_domains": _INCLUDE_DOMAINS,
}


@dataclass
class WebResearchResult:
    """Structured output from web research for one sector."""
    sector: str
    research_text: str
    citations: list[Citation] = field(default_factory=list)
    query_used: str = ""


def research_sector(sector: str) -> WebResearchResult:
    """
    Run BROAD web research for a single sector (fallback when no gap analysis).

    Makes one LLM call with the web-search plugin enabled.
    Returns grounded text + citations.
    """
    query = (
        f"For the Indian **{sector}** sector, find recent (2024-2026) data on:\n\n"
        "1. **Government scheme execution** — PLI disbursements, budget allocations, "
        "scheme progress updates, new policy announcements\n"
        "2. **Regulatory actions** — price controls (NLEM/NPPA), licensing changes, "
        "FDA/CDSCO actions, compliance requirements\n"
        "3. **Market data** — sector size, growth rate, export/import figures, "
        "FDI inflows\n"
        "4. **Industry challenges** — ground reality from industry bodies, "
        "execution gaps, workforce issues, supply chain risks\n"
        "5. **Global/trade risks** — tariffs, geopolitical disruptions, "
        "trade policy shifts affecting the sector\n\n"
        "Focus on India-specific, authoritative sources. "
        "Include specific numbers, dates, and scheme names. "
        "Organize findings under the 5 categories above."
    )

    system = (
        "You are a research assistant gathering recent factual data about "
        "Indian economic sectors. Be specific — include numbers, dates, "
        "scheme names, and source references. Do NOT speculate. "
        "Only report what you find from web sources."
    )

    response: ChatResponse = openrouter_chat_rich(
        messages=[
            ChatMessage(role="system", content=system),
            ChatMessage(role="user", content=query),
        ],
        model=WEB_RESEARCH_MODEL,
        max_tokens=3000,
        json_mode=False,
        plugins=[_WEB_PLUGIN],
        timeout_s=120,
    )

    return WebResearchResult(
        sector=sector,
        research_text=response.content,
        citations=response.citations,
        query_used=query,
    )


def research_sector_targeted(
    sector: str,
    targeted_queries: list[str],
) -> WebResearchResult:
    """
    Run TARGETED web research for a sector using gap-specific queries.

    Makes one consolidated LLM call with all targeted questions bundled.
    This is more efficient than N separate calls and gives the model context
    to avoid duplication across answers.
    """
    # Build a consolidated query from the targeted questions
    numbered_queries = "\n".join(
        f"{i}. {q}" for i, q in enumerate(targeted_queries, 1)
    )

    query = (
        f"For the Indian **{sector}** sector, I need specific recent data "
        f"(2024-2026) to fill gaps in my existing research.\n\n"
        f"Please find authoritative answers to these specific questions:\n\n"
        f"{numbered_queries}\n\n"
        "For each question, provide:\n"
        "- Specific numbers, dates, scheme names\n"
        "- Source attribution where possible\n"
        "- Focus on India-specific, authoritative sources (govt, RBI, industry bodies)\n"
        "- If no reliable data is found for a question, say so explicitly.\n\n"
        "Organize your response by question number."
    )

    system = (
        "You are a research assistant filling specific data gaps for Indian "
        "macro-economic sector analysis. Be precise — cite numbers, dates, "
        "policy names, and sources. If data is unavailable or uncertain, "
        "say so explicitly rather than speculating."
    )

    response: ChatResponse = openrouter_chat_rich(
        messages=[
            ChatMessage(role="system", content=system),
            ChatMessage(role="user", content=query),
        ],
        model=WEB_RESEARCH_MODEL,
        max_tokens=4000,
        json_mode=False,
        plugins=[_WEB_PLUGIN],
        timeout_s=150,
    )

    return WebResearchResult(
        sector=sector,
        research_text=response.content,
        citations=response.citations,
        query_used=query,
    )


def format_web_research_for_prompt(result: WebResearchResult) -> str:
    """Format web research result into a text block for the analysis prompt."""
    lines = [
        f"=== WEB RESEARCH: {result.sector} (live data, {len(result.citations)} sources) ===\n",
        result.research_text,
    ]

    if result.citations:
        lines.append("\n\nSources:")
        seen = set()
        for c in result.citations:
            if c.url not in seen:
                seen.add(c.url)
                lines.append(f"  • [{c.title}]({c.url})")

    return "\n".join(lines)
