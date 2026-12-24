"""
LangGraph single-stock & sub-category policy-promise verification pipeline.

Replaces generic per-company search templates with a 4-node verification graph:
  bind_policy_context -> company_gap_analysis -> targeted_company_research -> score_and_merge

Each company's granular ``(sub_sector, value_chain_role)`` binds to relevant
``PolicyClaim`` records, ``HousePolicyThesis``, and walk-vs-talk KPIs before
generating targeted verification queries and scoring raw financials in Python.
"""
from __future__ import annotations

import json
import logging
from collections.abc import Callable, Iterable, Mapping
from datetime import UTC, datetime
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from indian_portfolio_agent.analysis.company_scorecard import default_archetype_for_sector
from indian_portfolio_agent.analysis.policy_claims import (
    HousePolicyThesis,
    PolicyClaim,
    load_house_policy_theses,
    load_policy_claims,
)
from indian_portfolio_agent.analysis.policy_context import (
    AnalystQueryConfig,
    CompanyPolicyContext,
    build_company_policy_context,
    build_default_company_queries,
    format_policy_context_brief,
    load_analyst_query_config,
)
from indian_portfolio_agent.analysis.sector_quant_pulse import load_sector_quant_pulses
from indian_portfolio_agent.analysis.survey_sentiment import load_survey_sentiment
from indian_portfolio_agent.portfolio.grounding import merge_company_quant_and_qual
from indian_portfolio_agent.portfolio.sectors import load_security_master

log = logging.getLogger(__name__)

# Injectable callables for clean deterministic tests
ChatJsonFn = Callable[[list[dict[str, str]], str], str]
WebSearchFn = Callable[[str, list[str], str], tuple[str, list[dict[str, str]]]]

DEFAULT_COMPANY_MODEL = "openai/gpt-4.1-mini"

_COMPANY_DOMAIN_FILTER: list[str] = [
    "screener.in",
    "bseindia.com",
    "nseindia.com",
    "moneycontrol.com",
    "economictimes.com",
    "livemint.com",
    "trendlyne.com",
    "pib.gov.in",
]

_GAP_PLANNER_SYSTEM = """\
You are a research planner verifying whether Indian macro and policy promises are
translating into company-level execution for ONE specific stock.

You receive:
- The company's canonical sector, granular sub_sector, and value_chain_role
- Bound official/policy claims & house structural thesis for its niche
- Sub-sector walk-vs-talk checkpoints
- Already grounded numeric metrics (skip searching what is already present)

Output STRICT JSON:
{
  "promise_verification_plan": [
    {"claim_or_theme": "<short id/theme>", "test_question": "<what must show up in results/concalls>"}
  ],
  "targeted_queries": [
    "<specific query 1 combining company name, sub-sector catalyst/policy mechanism, and FY26/27>",
    "<specific query 2 testing margin/order-book/capacity/regulatory conversion>",
    "<optional query 3 filling missing numeric metrics>"
  ]
}
Rules:
- Max 3 targeted_queries; never emit generic "India sector 2026" queries.
- Anchor every query to THIS company name and its niche policy/sub-category mechanics.
"""


class CompanyVerificationState(TypedDict, total=False):
    isin: str
    name: str
    sector: str
    sub_sector: str
    value_chain_role: str
    archetype: str
    as_of_date: str
    global_macro_brief: str
    allow_web: bool
    indexed_metrics: dict[str, Any]
    claims: list[PolicyClaim]
    house_thesis: HousePolicyThesis | None
    analyst_config: AnalystQueryConfig | None
    symbol: str
    quant_pulse_summary: str
    survey_summary: str
    execution_trend: dict[str, Any] | None

    # Populated during graph execution
    policy_context: CompanyPolicyContext
    policy_brief: str
    promise_verification_plan: list[dict[str, str]]
    targeted_queries: list[str]
    search_text: str
    web_citations: list[dict[str, str]]
    extracted_payload: dict[str, Any]
    scorecard: dict[str, Any]
    warnings: list[str]


def _default_chat_json(messages: list[dict[str, str]], model: str) -> str:
    from indian_portfolio_agent.llm import ChatMessage, openrouter_chat

    return openrouter_chat(
        [ChatMessage(role=m["role"], content=m["content"]) for m in messages],
        model=model or DEFAULT_COMPANY_MODEL,
        temperature=0.0,
        max_tokens=1600,
        json_mode=True,
    )


def _default_web_search(
    name: str,
    queries: list[str],
    policy_brief: str,
) -> tuple[str, list[dict[str, str]]]:
    from indian_portfolio_agent.llm import ChatMessage, openrouter_chat_rich

    numbered = "\n".join(f"{i}. {q}" for i, q in enumerate(queries, 1))
    user_prompt = (
        f"Research Indian listed company **{name}** using the targeted sub-category & "
        f"policy verification questions below:\n\n{numbered}\n\n"
        f"Context:\n{policy_brief}\n\n"
        "Also verify recent FY25/FY26/FY27 financial execution figures where missing "
        "(YoY rev/EBITDA/PAT growth %, CFO INR Cr, EBITDA INR Cr, FCF INR Cr, WC days, "
        "ROCE %, ROE %, GNPA %, LTM/Fwd EV/EBITDA, P/E, order book-to-bill, OEM/FDA/MoD approvals). "
        "Report only cited facts and dates; state explicitly if a metric is unavailable."
    )
    resp = openrouter_chat_rich(
        messages=[
            ChatMessage(
                role="system",
                content=(
                    "Gather verified financial, operational, and policy-conversion facts "
                    "for one Indian listed company with numbers, dates, and source attributions."
                ),
            ),
            ChatMessage(role="user", content=user_prompt),
        ],
        model=DEFAULT_COMPANY_MODEL,
        max_tokens=2800,
        json_mode=False,
        plugins=[{
            "id": "web",
            "max_results": 8,
            "include_domains": _COMPANY_DOMAIN_FILTER,
        }],
        timeout_s=120,
    )
    cites = [{"url": c.url, "title": c.title} for c in resp.citations]
    return resp.content, cites


def _strip_json_fences(raw: str) -> str:
    text = raw.strip()
    if text.startswith("```"):
        parts = text.split("\n", 1)
        text = parts[1] if len(parts) > 1 else ""
        if text.endswith("```"):
            text = text[:-3]
    return text.strip()


def _normalize_promise_checks(raw_checks: Any) -> list[dict[str, str]]:
    if not isinstance(raw_checks, list):
        return []
    valid_status = {"confirmed", "mixed", "unproven", "contradicted"}
    out: list[dict[str, str]] = []
    for item in raw_checks:
        if not isinstance(item, dict):
            continue
        theme = str(item.get("claim_or_theme") or item.get("claim_id") or "").strip()
        status = str(item.get("status") or "unproven").strip().lower()
        ev = str(item.get("evidence") or "").strip()
        if not theme or not ev:
            continue
        if status not in valid_status:
            status = "unproven"
        out.append({"claim_or_theme": theme, "status": status, "evidence": ev})
    return out[:6]


def create_company_verification_graph(
    *,
    planner_chat_fn: ChatJsonFn | None = None,
    search_fn: WebSearchFn | None = None,
    extract_chat_fn: ChatJsonFn | None = None,
    model: str = DEFAULT_COMPANY_MODEL,
):
    """Compile the 4-node LangGraph policy-promise verification graph for a single company."""
    planner = planner_chat_fn or _default_chat_json
    searcher = search_fn or _default_web_search
    extractor = extract_chat_fn or _default_chat_json

    def bind_policy_context(state: CompanyVerificationState) -> dict[str, Any]:
        isin = str(state.get("isin") or "").strip().upper()
        sector = str(state.get("sector") or "Unmapped").strip()
        sub_sec = str(state.get("sub_sector") or "").strip()
        role = str(state.get("value_chain_role") or "").strip()
        arch = str(state.get("archetype") or "").strip()

        if not sub_sec or not role or not arch:
            try:
                master = load_security_master()
                entry = master.get(isin, {})
                sub_sec = sub_sec or entry.get("sub_sector", "")
                role = role or entry.get("value_chain_role", "")
                arch = arch or entry.get("archetype", "")
                if not state.get("symbol"):
                    symbol = entry.get("symbol", "")
                else:
                    symbol = str(state.get("symbol") or "")
            except Exception:
                symbol = str(state.get("symbol") or "")
        else:
            symbol = str(state.get("symbol") or "")
        arch = arch or default_archetype_for_sector(sector)

        claims = state.get("claims")
        thesis = state.get("house_thesis")
        analyst_cfg = state.get("analyst_config")
        quant_summary = str(state.get("quant_pulse_summary") or "").strip()
        survey_summary = str(state.get("survey_summary") or "").strip()
        resolved_sub = sub_sec or "general_equity"

        if claims is None or thesis is None or analyst_cfg is None or not quant_summary or not survey_summary:
            try:
                from indian_portfolio_agent.store.paths import get_paths
                data_dir = get_paths().data_dir
                if claims is None:
                    claims = load_policy_claims(data_dir / "policy_claims.yaml")
                if thesis is None:
                    thesis = load_house_policy_theses(data_dir / "house_policy_thesis.yaml").get(sector)
                if analyst_cfg is None:
                    analyst_cfg = load_analyst_query_config(data_dir / "analyst_query_config.yaml")
                if not quant_summary:
                    sec_pulses, sub_pulses = load_sector_quant_pulses(data_dir / "india_sector_quant.yaml")
                    qp = sub_pulses.get(resolved_sub) or sec_pulses.get(sector)
                    if qp is not None:
                        quant_summary = f"{qp.pulse_label} ({qp.execution_pulse_score:+.1f}) — {qp.citation}"
                if not survey_summary:
                    sv_map = load_survey_sentiment(data_dir / "economic_survey_sentiment.yaml")
                    sv = sv_map.get(sector)
                    if sv is not None:
                        survey_summary = (
                            f"EconSurvey {sv.latest_year} (n={sv.record_count}): "
                            f"thrust={sv.net_thrust_pct:+.0f}%, friction={sv.friction_ratio:.2f}, sentiment={sv.sentiment_score:+.1f}"
                        )
            except Exception:
                claims = claims or []
                analyst_cfg = analyst_cfg or AnalystQueryConfig.empty()

        ctx = build_company_policy_context(
            isin=isin,
            name=str(state.get("name") or isin),
            canonical_sector=sector,
            sub_sector=sub_sec,
            value_chain_role=role or "all",
            archetype=arch,
            claims=claims or (),
            house_thesis=thesis,
            indexed_metrics=state.get("indexed_metrics"),
            as_of_date=state.get("as_of_date"),
            analyst_config=analyst_cfg,
            symbol=symbol,
            quant_pulse_summary=quant_summary,
            survey_sentiment_summary=survey_summary,
            execution_trend=state.get("execution_trend"),
        )
        return {
            "sub_sector": ctx.sub_sector,
            "value_chain_role": ctx.value_chain_role,
            "archetype": ctx.archetype,
            "policy_context": ctx,
            "policy_brief": format_policy_context_brief(ctx),
        }

    def company_gap_analysis(state: CompanyVerificationState) -> dict[str, Any]:
        ctx = state["policy_context"]
        brief = state["policy_brief"]
        warnings = list(state.get("warnings") or [])
        fallback_queries = build_default_company_queries(ctx)

        if not state.get("allow_web", True):
            return {
                "promise_verification_plan": [],
                "targeted_queries": fallback_queries,
                "warnings": warnings,
            }

        macro_ctx = state.get("global_macro_brief") or ""
        prompt = f"{brief}\n\nGlobal Macro Backdrop:\n{macro_ctx}" if macro_ctx else brief
        try:
            raw = planner(
                [
                    {"role": "system", "content": _GAP_PLANNER_SYSTEM},
                    {"role": "user", "content": prompt},
                ],
                model,
            )
            parsed = json.loads(_strip_json_fences(raw))
            llm_queries = [
                str(q).strip() for q in (parsed.get("targeted_queries") or []) if str(q).strip()
            ][:3]
            # Analyst-pinned company queries always take priority ahead of LLM proposals.
            queries: list[str] = []
            for q in [*ctx.custom_queries, *llm_queries]:
                if q and q not in queries:
                    queries.append(q)
            queries = queries[:4]
            plan = [
                {
                    "claim_or_theme": str(p.get("claim_or_theme") or "").strip(),
                    "test_question": str(p.get("test_question") or "").strip(),
                }
                for p in (parsed.get("promise_verification_plan") or [])
                if isinstance(p, dict) and p.get("claim_or_theme")
            ]
            return {
                "promise_verification_plan": plan,
                "targeted_queries": queries or fallback_queries,
                "warnings": warnings,
            }
        except Exception as exc:
            log.warning("Company gap planner fallback for %s (%s): %s", ctx.name, ctx.isin, exc)
            warnings.append(f"Planner fallback for {ctx.name}: {exc}")
            return {
                "promise_verification_plan": [],
                "targeted_queries": fallback_queries,
                "warnings": warnings,
            }

    def targeted_company_research(state: CompanyVerificationState) -> dict[str, Any]:
        ctx = state["policy_context"]
        if not state.get("allow_web", True):
            return {"search_text": "", "web_citations": [], "extracted_payload": {}}

        queries = state.get("targeted_queries") or build_default_company_queries(ctx)
        search_text, citations = searcher(ctx.name, queries, state.get("policy_brief", ""))

        plan_txt = json.dumps(state.get("promise_verification_plan") or [], indent=2)
        extract_prompt = (
            f"Extract ONLY raw verified numbers, operational evidence, and policy-promise "
            f"verification checks for {ctx.name} ({ctx.isin}, {ctx.canonical_sector} / {ctx.sub_sector_label}).\n"
            "Do NOT invent numbers; use null when unavailable.\n\n"
            "SCORING RUBRIC FOR QUALITATIVE FIELDS (0 to 3; evaluate strictly from FINDINGS, never copy placeholder text):\n"
            "- qualification_score:\n"
            "  3 = Proven customer/regulatory qualification & commercialised assets (e.g., dedicated MPP/Zone-4 at >=65% utilisation, USFDA/EDQM/MoD/global OEM approvals, or proprietary specialty/CDMO IP).\n"
            "  2 = Partial/ramping qualification, integrated manufacturing capacity with rising export/specialty traction, or initial approvals.\n"
            "  1 = Commodity/spot production or new capex built without commercial qualification or clear IP edge.\n"
            "  0 = Failed qualification, idle/stalled capacity, or severe quality/regulatory setback.\n"
            "- repeatability_score:\n"
            "  3 = Contracted multi-year LTSAs / take-or-pay agreements, CDMO order book visibility, or recurring institutional wallet-share gains.\n"
            "  2 = Recurring specialty customer relationships & multi-quarter operating persistence without formal take-or-pay lock-ins.\n"
            "  1 = Purely spot/demand-driven business with no fixed long-term contracts, short order visibility, or cyclical volume.\n"
            "  0 = Declining/churning customer base or unsustainable one-off revenue.\n\n"
            f"Policy Context:\n{state.get('policy_brief', '')}\n\n"
            f"Verification Plan:\n{plan_txt}\n\n"
            "Return STRICT JSON matching this schema:\n"
            "{\n"
            f'  "isin": "{ctx.isin}", "name": "{ctx.name}", "sector": "{ctx.canonical_sector}",\n'
            '  "as_of_date": "YYYY-MM-DD or quarter label",\n'
            '  "rev_growth_yoy_pct": null, "ebitda_growth_yoy_pct": null, "pat_growth_yoy_pct": null,\n'
            '  "roce_pct": null, "roe_pct": null, "cfo_inr_cr": null, "ebitda_inr_cr": null,\n'
            '  "fcf_inr_cr": null, "wc_days": null, "gnpa_pct": null,\n'
            '  "ltm_ev_ebitda": null, "fwd_ev_ebitda": null, "pe_ratio": null, "fwd_pe_ratio": null,\n'
            '  "order_book_to_bill": null,\n'
            '  "qualification_score": "<int 0..3 per rubric>",\n'
            '  "qualification_evidence": "<1-2 concise sentences quoting real facts/plants/approvals from FINDINGS>",\n'
            '  "repeatability_score": "<int 0..3 per rubric>",\n'
            '  "repeatability_evidence": "<1-2 concise sentences quoting real contracts/LTSA/utilisation/demand model from FINDINGS>",\n'
            '  "policy_promise_checks": [\n'
            '    {"claim_or_theme": "string", "status": "confirmed | mixed | unproven | contradicted", "evidence": "concise cited fact"}\n'
            '  ],\n'
            f'  "macro_clusters": {json.dumps(list(ctx.macro_clusters))},\n'
            '  "summary": "<2-3 sentence thesis & policy-conversion verdict>"\n'
            "}\n\n"
            f"FINDINGS:\n{search_text}"
        )

        extracted: dict[str, Any] = {}
        try:
            raw_json = extractor(
                [
                    {
                        "role": "system",
                        "content": "Return STRICT JSON only. Extract factual numbers & cited promise checks; use null if unavailable.",
                    },
                    {"role": "user", "content": extract_prompt},
                ],
                model,
            )
            parsed = json.loads(_strip_json_fences(raw_json))
            if isinstance(parsed, dict):
                extracted = parsed
        except Exception as exc:
            log.warning("Company JSON extraction fallback for %s (%s): %s", ctx.name, ctx.isin, exc)

        return {
            "search_text": search_text,
            "web_citations": citations,
            "extracted_payload": extracted,
        }

    def score_and_merge(state: CompanyVerificationState) -> dict[str, Any]:
        ctx = state["policy_context"]
        indexed = dict(state.get("indexed_metrics") or {})
        web_payload = dict(state.get("extracted_payload") or {})

        if citations := list(state.get("web_citations") or []):
            web_payload.setdefault("web_citations", citations)
        web_payload["policy_promise_checks"] = _normalize_promise_checks(
            web_payload.get("policy_promise_checks")
        )
        web_payload["targeted_queries"] = list(state.get("targeted_queries") or [])
        web_payload["bound_policy_claims"] = [
            {
                "claim_id": c.claim_id,
                "source_type": c.source_type,
                "published_date": c.published_date,
                "direction": c.direction,
                "commitment_stage": c.commitment_stage,
                "sub_theme": c.sub_theme,
            }
            for c in ctx.bound_claims
        ]
        if indexed:
            web_payload.setdefault("verified_at", state.get("as_of_date") or datetime.now(UTC).date().isoformat())

        meta = {
            "isin": ctx.isin,
            "name": ctx.name,
            "sector": ctx.canonical_sector,
            "archetype": ctx.archetype,
            "sub_sector": ctx.sub_sector,
            "value_chain_role": ctx.value_chain_role,
            "macro_clusters": list(ctx.macro_clusters),
        }
        scorecard = merge_company_quant_and_qual(
            indexed or None,
            web_payload or None,
            fallback_meta=meta,
        )
        scorecard["sub_sector"] = ctx.sub_sector
        scorecard["sub_sector_label"] = ctx.sub_sector_label
        scorecard["value_chain_role"] = ctx.value_chain_role
        if state.get("execution_trend"):
            scorecard["execution_trend"] = dict(state["execution_trend"])
        return {"scorecard": scorecard}

    g = StateGraph(CompanyVerificationState)
    g.add_node("bind_policy_context", bind_policy_context)
    g.add_node("company_gap_analysis", company_gap_analysis)
    g.add_node("targeted_company_research", targeted_company_research)
    g.add_node("score_and_merge", score_and_merge)

    g.add_edge(START, "bind_policy_context")
    g.add_edge("bind_policy_context", "company_gap_analysis")
    g.add_edge("company_gap_analysis", "targeted_company_research")
    g.add_edge("targeted_company_research", "score_and_merge")
    g.add_edge("score_and_merge", END)
    return g.compile()


def verify_company_with_graph(
    *,
    isin: str,
    name: str,
    sector: str,
    sub_sector: str = "",
    value_chain_role: str = "",
    archetype: str = "",
    global_macro_brief: str = "",
    allow_web: bool = True,
    indexed_metrics: Mapping[str, Any] | None = None,
    claims: Iterable[PolicyClaim] | None = None,
    house_thesis: HousePolicyThesis | None = None,
    analyst_config: AnalystQueryConfig | None = None,
    symbol: str = "",
    as_of_date: str | None = None,
    quant_pulse_summary: str = "",
    survey_summary: str = "",
    execution_trend: Mapping[str, Any] | None = None,
    planner_chat_fn: ChatJsonFn | None = None,
    search_fn: WebSearchFn | None = None,
    extract_chat_fn: ChatJsonFn | None = None,
    model: str = DEFAULT_COMPANY_MODEL,
) -> dict[str, Any]:
    """Run the 4-node sub-category + policy-promise verification graph for one company."""
    compiled = create_company_verification_graph(
        planner_chat_fn=planner_chat_fn,
        search_fn=search_fn,
        extract_chat_fn=extract_chat_fn,
        model=model,
    )
    init_state: CompanyVerificationState = {
        "isin": isin.strip().upper(),
        "name": name.strip(),
        "sector": sector.strip(),
        "sub_sector": sub_sector,
        "value_chain_role": value_chain_role,
        "archetype": archetype,
        "symbol": symbol,
        "as_of_date": as_of_date or datetime.now(UTC).date().isoformat(),
        "global_macro_brief": global_macro_brief,
        "allow_web": allow_web,
        "indexed_metrics": dict(indexed_metrics or {}),
        "claims": list(claims) if claims is not None else [],
        "house_thesis": house_thesis,
        "analyst_config": analyst_config,
        "quant_pulse_summary": quant_pulse_summary,
        "survey_summary": survey_summary,
        "execution_trend": dict(execution_trend) if execution_trend else None,
        "warnings": [],
    }
    if claims is None:
        init_state.pop("claims", None)
    if analyst_config is None:
        init_state.pop("analyst_config", None)
    final_state = compiled.invoke(init_state)
    return dict(final_state["scorecard"])
