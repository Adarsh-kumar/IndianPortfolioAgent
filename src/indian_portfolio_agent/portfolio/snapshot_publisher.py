"""
Snapshot QA diff gate & atomic publisher (Phase 1 Increment 1C).

Validates candidate ``DiagnosticSnapshotBundle`` updates against the currently
published snapshot (`latest.json`) before promoting them to live runtime state.
"""
from __future__ import annotations

import json
import os
import re
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from indian_portfolio_agent.portfolio.snapshot_store import (
    DiagnosticSnapshotBundle,
    write_bundle_to_file,
)
from indian_portfolio_agent.retrieve.macro_sync import MacroFreshnessReport


class SnapshotGateError(RuntimeError):
    """Raised when candidate snapshot fails QA safety gates."""

    def __init__(self, failures: tuple[str, ...]) -> None:
        self.failures = failures
        super().__init__("Snapshot QA gate failed: " + "; ".join(failures))


@dataclass(frozen=True)
class StageShift:
    isin: str
    name: str
    old_stage: int
    new_stage: int
    delta: int
    old_as_of: str
    new_as_of: str


@dataclass(frozen=True)
class SnapshotQADiff:
    candidate_version: str
    previous_version: str | None
    candidate_companies: int
    previous_companies: int
    added_isins: tuple[str, ...]
    removed_isins: tuple[str, ...]
    stage_counts: dict[int, int]
    enrichment_tier_counts: dict[str, int]
    data_mix_counts: dict[str, int]
    stage_shifts: tuple[StageShift, ...]
    large_stage_jumps_without_new_date: int
    new_value_traps: tuple[str, ...]
    coverage_vs_master_pct: float
    macro_fresh_count: int | None
    macro_stale_count: int | None
    macro_missing_count: int | None
    gate_failures: tuple[str, ...]

    @property
    def passed(self) -> bool:
        return len(self.gate_failures) == 0


@dataclass(frozen=True)
class PublishedSnapshotPaths:
    archive_path: Path
    latest_path: Path
    qa_report_path: Path


def diff_snapshot_bundles(
    candidate: DiagnosticSnapshotBundle,
    previous: DiagnosticSnapshotBundle | None = None,
    *,
    macro_freshness: MacroFreshnessReport | None = None,
    min_coverage_pct: float = 0.0,
    max_unexplained_stage_jumps: int = 25,
    max_stale_macro_count: int | None = None,
) -> SnapshotQADiff:
    """Compare candidate bundle against previous snapshot and run sanity gates."""
    cand_cards = candidate.company_scorecards
    prev_cards = previous.company_scorecards if previous is not None else {}

    cand_isins = set(cand_cards)
    prev_isins = set(prev_cards)
    added = tuple(sorted(cand_isins - prev_isins))
    removed = tuple(sorted(prev_isins - cand_isins))

    stage_counter: Counter[int] = Counter()
    tier_counter: Counter[str] = Counter()
    mix_counter: Counter[str] = Counter()
    new_traps: list[str] = []

    for isin, sc in cand_cards.items():
        stg = int(sc.get("company_stage", 0))
        stage_counter[stg] += 1
        tier = str(sc.get("enrichment_tier") or "unknown")
        tier_counter[tier] += 1
        mix = str(sc.get("data_mix") or sc.get("provenance") or "unknown")
        mix_counter[mix] += 1
        flags = set(sc.get("broken_link_flags") or [])
        prev_flags = set((prev_cards.get(isin) or {}).get("broken_link_flags") or [])
        if "value_trap_risk" in flags and "value_trap_risk" not in prev_flags:
            new_traps.append(isin)

    shifts: list[StageShift] = []
    unexplained_jumps = 0
    for isin in sorted(cand_isins & prev_isins):
        cur = cand_cards[isin]
        old = prev_cards[isin]
        old_s = int(old.get("company_stage", 0))
        new_s = int(cur.get("company_stage", 0))
        if old_s != new_s:
            old_dt = str(old.get("as_of_date") or "")
            new_dt = str(cur.get("as_of_date") or "")
            delta = new_s - old_s
            shifts.append(StageShift(
                isin=isin,
                name=str(cur.get("name") or isin),
                old_stage=old_s,
                new_stage=new_s,
                delta=delta,
                old_as_of=old_dt,
                new_as_of=new_dt,
            ))
            if abs(delta) >= 2 and (not new_dt or new_dt <= old_dt):
                unexplained_jumps += 1

    # Coverage relative to active security_master (excluding ETFs starting with INF)
    master_direct = [
        i for i in candidate.security_master if not i.upper().startswith("INF")
    ]
    denom = len(master_direct) if master_direct else len(cand_cards)
    covered_direct = len([i for i in master_direct if i in cand_cards]) if master_direct else len(cand_cards)
    coverage_pct = round((covered_direct / denom * 100.0), 1) if denom > 0 else 100.0

    failures: list[str] = []
    if len(cand_cards) == 0:
        failures.append("candidate snapshot contains 0 scored companies")
    if min_coverage_pct > 0 and coverage_pct < min_coverage_pct:
        failures.append(
            f"security_master coverage {coverage_pct:.1f}% is below threshold {min_coverage_pct:.1f}%"
        )
    if previous is not None and unexplained_jumps > max_unexplained_stage_jumps:
        failures.append(
            f"{unexplained_jumps} holdings shifted >=2 stages without a newer filing date "
            f"(limit {max_unexplained_stage_jumps})"
        )
    if macro_freshness is not None and max_stale_macro_count is not None:
        if len(macro_freshness.stale_series) > max_stale_macro_count:
            failures.append(
                f"{len(macro_freshness.stale_series)} stale macro indicators exceed limit {max_stale_macro_count}"
            )

    return SnapshotQADiff(
        candidate_version=candidate.snapshot_version,
        previous_version=previous.snapshot_version if previous is not None else None,
        candidate_companies=len(cand_cards),
        previous_companies=len(prev_cards),
        added_isins=added,
        removed_isins=removed,
        stage_counts={i: stage_counter.get(i, 0) for i in range(5)},
        enrichment_tier_counts=dict(sorted(tier_counter.items())),
        data_mix_counts=dict(sorted(mix_counter.items())),
        stage_shifts=tuple(shifts),
        large_stage_jumps_without_new_date=unexplained_jumps,
        new_value_traps=tuple(sorted(new_traps)),
        coverage_vs_master_pct=coverage_pct,
        macro_fresh_count=len(macro_freshness.fresh_series) if macro_freshness else None,
        macro_stale_count=len(macro_freshness.stale_series) if macro_freshness else None,
        macro_missing_count=len(macro_freshness.missing_series) if macro_freshness else None,
        gate_failures=tuple(failures),
    )


def _safe_filename_stem(version: str) -> str:
    stem = re.sub(r"[^A-Za-z0-9_.-]+", "-", version).strip("-")
    return stem or "snapshot"


def publish_snapshot_bundle(
    candidate: DiagnosticSnapshotBundle,
    *,
    snapshots_dir: Path,
    diff: SnapshotQADiff,
    force: bool = False,
) -> PublishedSnapshotPaths:
    """Persist archived snapshot, QA report, and atomically update ``latest.json``."""
    if not diff.passed and not force:
        raise SnapshotGateError(diff.gate_failures)

    snapshots_dir.mkdir(parents=True, exist_ok=True)
    stem = _safe_filename_stem(candidate.snapshot_version)
    archive_path = snapshots_dir / f"{stem}.json"
    qa_path = snapshots_dir / f"{stem}.qa.json"
    latest_path = snapshots_dir / "latest.json"
    tmp_latest = snapshots_dir / f".latest.{os.getpid()}.tmp"

    write_bundle_to_file(candidate, archive_path)
    qa_payload: dict[str, Any] = asdict(diff)
    qa_payload["passed"] = diff.passed
    qa_path.write_text(json.dumps(qa_payload, indent=2), encoding="utf-8")

    # Atomic replace for latest.json so readers never observe partial writes
    write_bundle_to_file(candidate, tmp_latest)
    os.replace(tmp_latest, latest_path)

    return PublishedSnapshotPaths(
        archive_path=archive_path,
        latest_path=latest_path,
        qa_report_path=qa_path,
    )
