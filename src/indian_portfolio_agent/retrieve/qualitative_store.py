"""
Persistence helpers for verified per-company qualitative moat & promise checks.

Provides safe SQLite/Postgres read & upsert operations for ``CompanyQualitative``
so ``providers.py``, ``snapshot_store.py``, and ``api/app.py`` can merge verified
qualitative evidence with indexed ``CompanyMetric`` financials cleanly.
"""
from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from indian_portfolio_agent.db.models import CompanyQualitative
from indian_portfolio_agent.portfolio.grounding import extract_qualitative_fields


def _safe_json_loads(raw: str, default: Any) -> Any:
    if not raw:
        return default
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, type(default)) else default
    except ValueError:
        return default


def qualitative_row_to_dict(row: CompanyQualitative) -> dict[str, Any]:
    base_payload = _safe_json_loads(row.payload_json, {})
    out: dict[str, Any] = dict(base_payload) if isinstance(base_payload, dict) else {}
    out.update({
        "isin": row.isin.upper(),
        "name": row.name or out.get("name", row.isin),
        "sector": row.sector or out.get("sector", "Unmapped"),
        "sub_sector": row.sub_sector or out.get("sub_sector", ""),
        "value_chain_role": row.value_chain_role or out.get("value_chain_role", ""),
        "qualification_score": row.qualification_score,
        "qualification_evidence": row.qualification_evidence,
        "repeatability_score": row.repeatability_score,
        "repeatability_evidence": row.repeatability_evidence,
        "order_book_to_bill": row.order_book_to_bill,
        "policy_promise_checks": _safe_json_loads(row.policy_promise_checks_json, []),
        "bound_policy_claims": _safe_json_loads(row.bound_policy_claims_json, []),
        "targeted_queries": _safe_json_loads(row.targeted_queries_json, []),
        "web_citations": _safe_json_loads(row.web_citations_json, []),
        "summary": row.summary,
        "provenance": row.provenance or "web",
        "verified_at": row.verified_at or (row.updated_at.date().isoformat() if row.updated_at else ""),
    })
    return out


def load_company_qualitative_map(
    session: Session,
    *,
    isins: Iterable[str] | None = None,
) -> dict[str, dict[str, Any]]:
    """Load verified qualitative records keyed by uppercase ISIN."""
    CompanyQualitative.__table__.create(session.get_bind(), checkfirst=True)
    stmt = select(CompanyQualitative)
    if isins is not None:
        normalized = [str(i).strip().upper() for i in isins if str(i).strip()]
        if not normalized:
            return {}
        stmt = stmt.where(CompanyQualitative.isin.in_(normalized))
    return {
        row.isin.upper(): qualitative_row_to_dict(row)
        for row in session.scalars(stmt)
    }


def upsert_company_qualitative(
    session: Session,
    scorecard: Mapping[str, Any],
) -> CompanyQualitative:
    """Persist verified qualitative fields & promise checks for one ISIN."""
    CompanyQualitative.__table__.create(session.get_bind(), checkfirst=True)
    isin = str(scorecard.get("isin") or "").strip().upper()
    if not isin:
        raise ValueError("Cannot store CompanyQualitative without ISIN.")

    qual = extract_qualitative_fields(scorecard)
    verified_at = (
        str(qual.get("qualitative_verified_at") or scorecard.get("as_of_date") or "").strip()
        or datetime.now(UTC).date().isoformat()
    )

    row = session.get(CompanyQualitative, isin)
    if row is None:
        row = CompanyQualitative(isin=isin)
        session.add(row)

    row.name = str(scorecard.get("name") or row.name or isin)[:200]
    row.sector = str(scorecard.get("sector") or row.sector or "Unmapped")[:64]
    row.sub_sector = str(scorecard.get("sub_sector") or row.sub_sector or "")[:64]
    row.value_chain_role = str(scorecard.get("value_chain_role") or row.value_chain_role or "")[:32]
    if "qualification_score" in qual:
        row.qualification_score = qual["qualification_score"]
    if "qualification_evidence" in qual:
        row.qualification_evidence = str(qual["qualification_evidence"])
    if "repeatability_score" in qual:
        row.repeatability_score = qual["repeatability_score"]
    if "repeatability_evidence" in qual:
        row.repeatability_evidence = str(qual["repeatability_evidence"])
    if "order_book_to_bill" in qual:
        row.order_book_to_bill = qual["order_book_to_bill"]

    if "policy_promise_checks" in qual:
        row.policy_promise_checks_json = json.dumps(qual["policy_promise_checks"])
    if "bound_policy_claims" in qual:
        row.bound_policy_claims_json = json.dumps(qual["bound_policy_claims"])
    if "targeted_queries" in qual:
        row.targeted_queries_json = json.dumps(qual["targeted_queries"])
    if "web_citations" in qual:
        row.web_citations_json = json.dumps(qual["web_citations"])
    if "summary" in qual:
        row.summary = str(qual["summary"])

    row.provenance = str(scorecard.get("provenance") or "web")[:16]
    row.verified_at = verified_at
    # Keep serializable subset for web-only/macro_exposure recovery if CompanyMetric is absent
    snapshot_payload = {
        k: scorecard[k]
        for k in ("archetype", "macro_exposure", "financial_ratios", "raw_metrics")
        if k in scorecard
    }
    row.payload_json = json.dumps(snapshot_payload)
    session.flush()
    return row
