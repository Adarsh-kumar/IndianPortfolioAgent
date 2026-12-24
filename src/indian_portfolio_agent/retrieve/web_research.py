"""
Web research layer: uses OpenRouter web-search plugin to gather
real-time ground-truth data for a sector.

This fills the gap between static Economic Survey policy dossiers and
the real world — market figures, regulatory actions, industry reporting.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from indian_portfolio_agent.llm import (
    ChatMessage,
    ChatResponse,
    Citation,
    openrouter_chat,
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


def _strip_json_fences(raw: str) -> str:
    text = raw.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1]
        if text.endswith("```"):
            text = text[:-3]
    return text.strip()


def research_global_macro(as_of_date: str) -> dict[str, Any]:
    """Gather latest India + US + China macro indicators and policy notes via web search."""
    query = (
        f"Gather the latest authoritative macro-economic indicators and policy updates as of {as_of_date} "
        "across India, the United States, and China:\n"
        "1. Rates & inflation: US 10Y Treasury yield %, Fed Funds rate %, India 10Y G-Sec yield %, "
        "RBI Repo rate %, India CPI YoY %.\n"
        "2. Liquidity, FX & flows: DXY index, USD/INR rate, USD/INR YoY % change, US High-Yield OAS (bps), "
        "recent 90-day net FPI equity flows in India (INR crore).\n"
        "3. Domestic growth & credit: India bank credit growth YoY %, India Manufacturing PMI, Union govt capex YoY %.\n"
        "4. China & commodities: Brent crude (USD/bbl), China PPI YoY %, USD/CNY, US ISM Manufacturing PMI.\n"
        "5. Brief 1-2 line policy notes for India (RBI/Budget/DGTR), US (Fed/tariffs/BIS), and China (stimulus/rebates/export controls)."
    )
    system = (
        "You are a macro research assistant. Use web search to find current authoritative figures "
        "(RBI, MOSPI, FRED, Fed, NSDL, NBS/TradingEconomics). Never invent numbers; use null if unavailable."
    )
    search_resp = openrouter_chat_rich(
        messages=[ChatMessage(role="system", content=system), ChatMessage(role="user", content=query)],
        model=WEB_RESEARCH_MODEL,
        max_tokens=3000,
        json_mode=False,
        plugins=[{
            "id": "web",
            "max_results": 10,
            "include_domains": [
                "rbi.org.in", "pib.gov.in", "mospi.gov.in", "fred.stlouisfed.org",
                "federalreserve.gov", "nsdl.co.in", "economictimes.com", "reuters.com",
            ],
        }],
        timeout_s=120,
    )

    extract_prompt = (
        f"Convert these macro findings into STRICT JSON for as_of_date={as_of_date}.\n"
        "Each numeric field must be either null or {\"value\": number, \"source_ref\": \"source & date\"}.\n"
        "Schema:\n"
        "{\n"
        f'  "as_of_date": "{as_of_date}",\n'
        '  "us_10y_yield_pct": null, "in_10y_yield_pct": null, "fed_funds_rate_pct": null,\n'
        '  "rbi_repo_rate_pct": null, "india_cpi_yoy_pct": null, "dxy_index": null,\n'
        '  "usd_inr": null, "usd_inr_yoy_pct": null, "us_hy_oas_bps": null,\n'
        '  "net_fpi_equity_90d_inr_cr": null, "india_credit_growth_yoy_pct": null,\n'
        '  "india_mfg_pmi": null, "union_capex_ytd_yoy_pct": null, "brent_crude_usd": null,\n'
        '  "china_ppi_yoy_pct": null, "usd_cny": null, "us_ism_mfg_pmi": null,\n'
        '  "india_policy_notes": ["string"], "us_policy_notes": ["string"], "china_policy_notes": ["string"]\n'
        "}\n\n"
        f"FINDINGS:\n{search_resp.content}"
    )
    raw_json = openrouter_chat(
        messages=[
            ChatMessage(role="system", content="Return STRICT JSON only. Use null for missing metrics."),
            ChatMessage(role="user", content=extract_prompt),
        ],
        model=WEB_RESEARCH_MODEL,
        max_tokens=2000,
        temperature=0.0,
        json_mode=True,
    )
    parsed = json.loads(_strip_json_fences(raw_json))
    if not isinstance(parsed, dict):
        parsed = {"as_of_date": as_of_date}
    parsed["web_citations"] = [{"url": c.url, "title": c.title} for c in search_resp.citations]
    return parsed


def research_company_scorecard(
    isin: str,
    name: str,
    sector: str,
    global_macro_brief: str = "",
    *,
    sub_sector: str = "",
    value_chain_role: str = "",
    archetype: str = "",
    indexed_metrics: dict[str, Any] | None = None,
    claims: Any = None,
    house_thesis: Any = None,
    analyst_config: Any = None,
    symbol: str = "",
    quant_pulse_summary: str = "",
    survey_summary: str = "",
    execution_trend: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run the LangGraph sub-category + policy-promise verification graph for one company."""
    from indian_portfolio_agent.graph.company_workflow import verify_company_with_graph

    return verify_company_with_graph(
        isin=isin,
        name=name,
        sector=sector,
        sub_sector=sub_sector,
        value_chain_role=value_chain_role,
        archetype=archetype,
        global_macro_brief=global_macro_brief,
        allow_web=True,
        indexed_metrics=indexed_metrics,
        claims=claims,
        house_thesis=house_thesis,
        analyst_config=analyst_config,
        symbol=symbol,
        quant_pulse_summary=quant_pulse_summary,
        survey_summary=survey_summary,
        execution_trend=execution_trend,
    )
