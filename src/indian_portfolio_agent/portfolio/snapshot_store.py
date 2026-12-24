"""
Immutable published intelligence snapshot loader for stateless B2B diagnostics.

Plane A produces a versioned ``DiagnosticSnapshotBundle`` containing:
- Tri-polar global macro snapshot & regime assessment (US + India + China)
- Security master (ISIN -> canonical_sector, archetype)
- Sector macro/evidence views
- Pre-computed company scorecards & views
- Admin-quarantined ISINs (FR-6 kill switch)

Plane B (``POST /v1/diagnose``) reads solely from an in-memory bundle without
live LLM calls, web calls, or database writes on client holdings.
"""
from __future__ import annotations

import json
import threading
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from indian_portfolio_agent.analysis.company_scorecard import (
    apply_company_scorecard,
    default_archetype_for_sector,
)
from indian_portfolio_agent.analysis.macro_regime import (
    GlobalMacroSnapshot,
    MacroRegimeAssessment,
    assess_macro_regime,
    snapshot_from_dict,
)
from indian_portfolio_agent.analysis.policy_claims import (
    PolicyClaim,
    active_claims_as_of,
    load_house_policy_theses,
    load_policy_claims,
    score_sector_policy,
    validate_policy_claim,
)
from indian_portfolio_agent.analysis.sector_matrix import derive_sector_views
from indian_portfolio_agent.analysis.sector_quant_pulse import load_sector_quant_pulses
from indian_portfolio_agent.analysis.sub_sector_execution import (
    SubSectorExecutionView,
    derive_sub_sector_execution_views,
)
from indian_portfolio_agent.analysis.survey_sentiment import load_survey_sentiment
from indian_portfolio_agent.analysis.trend_patterns import analyze_execution_trend
from indian_portfolio_agent.db.models import (
    CompanyMetric,
    CompanyMetricHistory,
    ResearchCache,
    Security,
)
from indian_portfolio_agent.portfolio.grounding import merge_company_quant_and_qual
from indian_portfolio_agent.portfolio.growth_alignment import CompanyView
from indian_portfolio_agent.portfolio.sectors import load_security_master
from indian_portfolio_agent.portfolio.sleeves import SectorView, load_sector_views
from indian_portfolio_agent.retrieve.providers import resolve_global_macro
from indian_portfolio_agent.retrieve.qualitative_store import load_company_qualitative_map

RULESET_VERSION = "0.1.0"


@dataclass(frozen=True)
class DiagnosticSnapshotBundle:
    """Self-contained, immutable intelligence state for <200ms diagnostics."""

    snapshot_version: str
    ruleset_version: str
    macro_snapshot: GlobalMacroSnapshot
    macro_assessment: MacroRegimeAssessment
    security_master: dict[str, dict[str, str]]
    sector_views: dict[str, SectorView]
    company_scorecards: dict[str, dict[str, Any]]
    company_views: dict[str, CompanyView]
    quarantined_isins: frozenset[str] = frozenset()
    sub_sector_execution: dict[str, SubSectorExecutionView] = field(default_factory=dict)
    active_policy_claims: tuple[PolicyClaim, ...] = ()

    def with_quarantined(self, isins: Iterable[str]) -> DiagnosticSnapshotBundle:
        """Return a new bundle excluding quarantined ISINs from active views."""
        qset = frozenset(i.strip().upper() for i in isins if str(i).strip())
        active_views = {
            k: v for k, v in self.company_views.items() if k not in qset
        }
        return replace(self, company_views=active_views, quarantined_isins=qset)


def scorecards_to_company_views(
    scorecards: dict[str, dict[str, Any]],
    *,
    quarantined_isins: frozenset[str] = frozenset(),
) -> dict[str, CompanyView]:
    out: dict[str, CompanyView] = {}
    for isin, sc in scorecards.items():
        key = isin.strip().upper()
        if key in quarantined_isins:
            continue
        dims = sc.get("dimensions") or {}
        garp = int((dims.get("garp_valuation") or {}).get("score", 1))
        exp = sc.get("macro_exposure") or {}
        out[key] = CompanyView(
            isin=key,
            company_stage=int(sc.get("company_stage", 0)),
            learning_score=float(sc.get("learning_score", 0.0)),
            garp_score=garp,
            company_cap_pct=float(sc.get("company_cap_pct", 0.0)),
            broken_link_flags=tuple(sc.get("broken_link_flags") or ()),
            macro_clusters=tuple(exp.get("macro_clusters") or ()),
            provenance=str(sc.get("provenance") or "indexed"),
        )
    return out


def _macro_snapshot_to_dict(snap: GlobalMacroSnapshot) -> dict[str, Any]:
    raw = asdict(snap)
    for k, v in list(raw.items()):
        if isinstance(v, tuple):
            raw[k] = list(v)
    return raw


def bundle_to_dict(bundle: DiagnosticSnapshotBundle) -> dict[str, Any]:
    serialized_claims: list[dict[str, Any]] = []
    for c in bundle.active_policy_claims:
        row = asdict(c)
        row["affected_clusters"] = list(c.affected_clusters)
        serialized_claims.append(row)

    return {
        "snapshot_version": bundle.snapshot_version,
        "ruleset_version": bundle.ruleset_version,
        "macro_snapshot": _macro_snapshot_to_dict(bundle.macro_snapshot),
        "security_master": bundle.security_master,
        "sector_views": {k: asdict(v) for k, v in bundle.sector_views.items()},
        "sub_sector_execution": {k: v.to_dict() for k, v in bundle.sub_sector_execution.items()},
        "active_policy_claims": serialized_claims,
        "company_scorecards": bundle.company_scorecards,
        "quarantined_isins": sorted(bundle.quarantined_isins),
    }


def bundle_from_dict(data: dict[str, Any]) -> DiagnosticSnapshotBundle:
    macro_snap = snapshot_from_dict(dict(data.get("macro_snapshot") or {}))
    macro_assess = assess_macro_regime(macro_snap)

    raw_master = data.get("security_master") or {}
    master: dict[str, dict[str, str]] = {}
    for k, v in raw_master.items():
        if not isinstance(v, dict):
            continue
        entry = {
            "canonical_sector": str(v.get("canonical_sector") or "Unmapped"),
            "archetype": str(v.get("archetype") or ""),
        }
        if v.get("sub_sector"):
            entry["sub_sector"] = str(v["sub_sector"])
        if v.get("value_chain_role"):
            entry["value_chain_role"] = str(v["value_chain_role"])
        for extra_k in ("symbol", "name"):
            if v.get(extra_k):
                entry[extra_k] = str(v[extra_k])
        master[str(k).strip().upper()] = entry

    raw_sectors = data.get("sector_views") or {}
    sectors: dict[str, SectorView] = {}
    for k, v in raw_sectors.items():
        if not isinstance(v, dict):
            continue
        sectors[k] = SectorView(
            sector=str(v.get("sector") or k),
            stage=v.get("stage"),
            rating=v.get("rating"),
            confidence=v.get("confidence"),
            max_position_pct=v.get("max_position_pct"),
            run_id=v.get("run_id"),
            axis_regime=v.get("axis_regime"),
            net_macro_score=v.get("net_macro_score"),
            headwind_axes=tuple(v.get("headwind_axes") or ()),
            structural_theme=str(v.get("structural_theme") or "NEUTRAL"),
            structural_score=v.get("structural_score"),
            policy_citations=tuple(v.get("policy_citations") or ()),
        )

    sub_exec: dict[str, SubSectorExecutionView] = {}
    for k, v in (data.get("sub_sector_execution") or {}).items():
        if isinstance(v, dict):
            sub_exec[k] = SubSectorExecutionView.from_dict(v)

    active_claims: list[PolicyClaim] = []
    for raw_c in (data.get("active_policy_claims") or []):
        if isinstance(raw_c, dict):
            try:
                active_claims.append(validate_policy_claim(raw_c))
            except ValueError:
                continue

    raw_cards = {
        str(k).strip().upper(): dict(v)
        for k, v in (data.get("company_scorecards") or {}).items()
        if isinstance(v, dict)
    }
    qset = frozenset(str(i).strip().upper() for i in (data.get("quarantined_isins") or []) if str(i).strip())
    views = scorecards_to_company_views(raw_cards, quarantined_isins=qset)

    return DiagnosticSnapshotBundle(
        snapshot_version=str(data.get("snapshot_version") or datetime.now(UTC).isoformat()),
        ruleset_version=str(data.get("ruleset_version") or RULESET_VERSION),
        macro_snapshot=macro_snap,
        macro_assessment=macro_assess,
        security_master=master,
        sector_views=sectors,
        company_scorecards=raw_cards,
        company_views=views,
        quarantined_isins=qset,
        sub_sector_execution=sub_exec,
        active_policy_claims=tuple(active_claims),
    )


def write_bundle_to_file(bundle: DiagnosticSnapshotBundle, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(bundle_to_dict(bundle), indent=2), encoding="utf-8")
    return path


def load_bundle_from_file(path: Path) -> DiagnosticSnapshotBundle:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("Invalid snapshot bundle JSON: expected object")
    return bundle_from_dict(raw)


def build_bundle_from_local_state(
    session: Session | None,
    *,
    data_dir: Path,
    outputs_dir: Path,
    include_research_cache: bool = True,
    use_output_overrides: bool = False,
    quarantined_isins: Iterable[str] = (),
    snapshot_version: str | None = None,
) -> DiagnosticSnapshotBundle:
    """Assemble a pre-computed bundle from local grounded stores (no web/LLM calls)."""
    master = load_security_master(data_dir / "security_master.csv")
    output_sectors = load_sector_views(outputs_dir) if use_output_overrides else {}

    sec_map: dict[str, str] = {
        isin: entry["canonical_sector"] for isin, entry in master.items()
    }
    scorecards: dict[str, dict[str, Any]] = {}

    if session is not None:
        macro_snap, macro_assess, _ = resolve_global_macro(session, allow_web=False)
        for sec in session.scalars(select(Security)):
            sec_map.setdefault(sec.isin.upper(), sec.canonical_sector)

        quant_by_isin: dict[str, dict[str, Any]] = {}
        for idx in session.scalars(select(CompanyMetric)):
            isin = idx.isin.upper()
            try:
                raw_row = json.loads(idx.metrics_json)
            except ValueError:
                continue
            if not isinstance(raw_row, dict):
                continue
            sector = sec_map.get(isin, str(raw_row.get("sector") or "Unmapped"))
            master_arch = master.get(isin, {}).get("archetype") or ""
            raw_row.setdefault("isin", isin)
            raw_row.setdefault("name", idx.name or isin)
            raw_row.setdefault("sector", sector)
            raw_row.setdefault("as_of_date", idx.as_of_date)
            if master_arch:
                raw_row["archetype"] = master_arch
            quant_by_isin[isin] = raw_row

        qual_by_isin = load_company_qualitative_map(session)
        if include_research_cache:
            for cached in session.scalars(
                select(ResearchCache).where(ResearchCache.cache_key.like("company:%"))
            ):
                isin = cached.cache_key.split(":", 1)[1].strip().upper()
                if isin in qual_by_isin:
                    continue
                try:
                    payload = json.loads(cached.payload_json)
                except ValueError:
                    continue
                if isinstance(payload, dict):
                    qual_by_isin[isin] = payload

        for isin in sorted(set(quant_by_isin) | set(qual_by_isin)):
            q_row = quant_by_isin.get(isin)
            qual_row = qual_by_isin.get(isin)
            master_entry = master.get(isin, {})
            sector = sec_map.get(
                isin,
                str((q_row or {}).get("sector") or (qual_row or {}).get("sector") or "Unmapped"),
            )
            meta = {
                "isin": isin,
                "name": str((q_row or {}).get("name") or (qual_row or {}).get("name") or master_entry.get("name") or isin),
                "sector": sector,
                "archetype": master_entry.get("archetype") or (qual_row or {}).get("archetype") or default_archetype_for_sector(sector),
                "sub_sector": master_entry.get("sub_sector") or (qual_row or {}).get("sub_sector") or "",
                "value_chain_role": master_entry.get("value_chain_role") or (qual_row or {}).get("value_chain_role") or "",
            }
            scorecards[isin] = merge_company_quant_and_qual(q_row, qual_row, fallback_meta=meta)
    else:
        today = datetime.now(UTC).date().isoformat()
        macro_snap = GlobalMacroSnapshot(as_of_date=today)
        macro_assess = assess_macro_regime(macro_snap)

    survey_sentiments = load_survey_sentiment(data_dir / "economic_survey_sentiment.yaml")
    sec_pulses, sub_pulses = load_sector_quant_pulses(data_dir / "india_sector_quant.yaml")
    base_sectors = derive_sector_views(
        macro_snap,
        macro_assess,
        overrides=output_sectors or None,
        survey_sentiments=survey_sentiments,
    )
    theses = load_house_policy_theses(data_dir / "house_policy_thesis.yaml")
    claims = load_policy_claims(data_dir / "policy_claims.yaml")
    as_of_str = macro_assess.as_of_date or datetime.now(UTC).date().isoformat()
    sector_views = {
        sec: score_sector_policy(
            sec,
            claims,
            theses.get(sec),
            sv,
            as_of_date=as_of_str,
            survey_sentiment=survey_sentiments.get(sec),
            quant_pulse=sec_pulses.get(sec),
        )
        for sec, sv in base_sectors.items()
    }

    # Attach multi-period execution & DMA trend patterns from CompanyMetricHistory (if available)
    hist_by_isin: dict[str, list[dict[str, Any]]] = {}
    if session is not None:
        try:
            CompanyMetricHistory.__table__.create(session.get_bind(), checkfirst=True)
            for hr in session.scalars(select(CompanyMetricHistory)):
                try:
                    m_payload = json.loads(hr.metrics_json)
                except ValueError:
                    continue
                if not isinstance(m_payload, dict):
                    continue
                hist_by_isin.setdefault(hr.isin.upper(), []).append({
                    "period_type": hr.period_type,
                    "period_end": hr.period_end,
                    "published_at": hr.published_at or hr.period_end,
                    "metrics": m_payload,
                })
        except Exception:
            hist_by_isin = {}

    # Merge any security_master sector entries missing from DB securities
    merged_master = dict(master)
    for isin, sector in sec_map.items():
        if isin not in merged_master:
            merged_master[isin] = {
                "canonical_sector": sector,
                "archetype": default_archetype_for_sector(sector),
            }

    for isin, sc in scorecards.items():
        entry = merged_master.get(isin, {})
        if entry.get("sub_sector"):
            sc.setdefault("sub_sector", entry["sub_sector"])
        if entry.get("value_chain_role"):
            sc.setdefault("value_chain_role", entry["value_chain_role"])
        hist_rows = hist_by_isin.get(isin, [])
        if hist_rows:
            fr = sc.get("financial_ratios") or sc.get("raw_metrics") or {}
            trend = analyze_execution_trend(
                hist_rows,
                as_of_date=as_of_str,
                pe_ratio=fr.get("pe_ratio") if isinstance(fr, dict) else None,
                debt_to_equity=fr.get("debt_to_equity") if isinstance(fr, dict) else None,
            )
            sc["execution_trend"] = trend.to_dict()

    active_claims = active_claims_as_of(claims, as_of_str)
    sub_exec = derive_sub_sector_execution_views(
        macro_snap=macro_snap,
        macro_assess=macro_assess,
        claims=active_claims,
        theses=theses,
        security_master=merged_master,
        company_scorecards=scorecards,
        as_of_date=as_of_str,
        survey_sentiments=survey_sentiments,
        quant_pulses={**sec_pulses, **sub_pulses},
    )

    qset = frozenset(str(i).strip().upper() for i in quarantined_isins if str(i).strip())
    views = scorecards_to_company_views(scorecards, quarantined_isins=qset)

    return DiagnosticSnapshotBundle(
        snapshot_version=snapshot_version or datetime.now(UTC).isoformat(),
        ruleset_version=RULESET_VERSION,
        macro_snapshot=macro_snap,
        macro_assessment=macro_assess,
        security_master=merged_master,
        sector_views=sector_views,
        company_scorecards=scorecards,
        company_views=views,
        quarantined_isins=qset,
        sub_sector_execution=sub_exec,
        active_policy_claims=tuple(active_claims),
    )


class SnapshotStore:
    """Thread-safe in-memory holder for the active published intelligence snapshot."""

    def __init__(
        self,
        bundle: DiagnosticSnapshotBundle | None = None,
        *,
        loader: Any | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self._bundle = bundle
        self._loader = loader

    def get_bundle(self) -> DiagnosticSnapshotBundle:
        with self._lock:
            if self._bundle is None:
                if self._loader is None:
                    raise RuntimeError("SnapshotStore initialized without a bundle or loader")
                self._bundle = self._loader()
            return self._bundle

    def set_bundle(self, bundle: DiagnosticSnapshotBundle) -> DiagnosticSnapshotBundle:
        with self._lock:
            self._bundle = bundle
            return self._bundle

    def reload(self) -> DiagnosticSnapshotBundle:
        if self._loader is None:
            return self.get_bundle()
        with self._lock:
            self._bundle = self._loader()
            return self._bundle

    def quarantine(self, isin: str) -> DiagnosticSnapshotBundle:
        with self._lock:
            cur = self.get_bundle()
            updated = cur.with_quarantined([*cur.quarantined_isins, isin])
            self._bundle = updated
            return updated

    def unquarantine(self, isin: str) -> DiagnosticSnapshotBundle:
        with self._lock:
            cur = self.get_bundle()
            target = isin.strip().upper()
            remaining = [i for i in cur.quarantined_isins if i != target]
            qset = frozenset(remaining)
            views = scorecards_to_company_views(cur.company_scorecards, quarantined_isins=qset)
            updated = replace(cur, company_views=views, quarantined_isins=qset)
            self._bundle = updated
            return updated
