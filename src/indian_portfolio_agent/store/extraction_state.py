"""
Document-level state machine for the structured extraction pipeline.

States
------
    pending     → Document discovered but not yet touched.
    splitting   → PDF → section splitting in progress.
    extracting  → LLM extraction running; tracks per-section progress.
    done        → All sections extracted & JSON persisted.
    failed      → An unrecoverable error occurred (message stored).

Transitions
-----------
    pending  ──▶  splitting  ──▶  extracting  ──▶  done
                       │               │
                       ▼               ▼
                     failed          failed

The state file lives at ``data/state/extraction_state.json``.
"""
from __future__ import annotations

import json
from enum import Enum
from pathlib import Path
from typing import Any


class DocStatus(str, Enum):
    PENDING = "pending"
    SPLITTING = "splitting"
    EXTRACTING = "extracting"
    DONE = "done"
    FAILED = "failed"


class DocState:
    """Runtime representation of a single document's extraction state."""

    __slots__ = ("doc_id", "status", "total_sections", "completed_sections", "error")

    def __init__(
        self,
        doc_id: str,
        status: DocStatus = DocStatus.PENDING,
        total_sections: int = 0,
        completed_sections: list[int] | None = None,
        error: str | None = None,
    ) -> None:
        self.doc_id = doc_id
        self.status = status
        self.total_sections = total_sections
        self.completed_sections: list[int] = completed_sections or []
        self.error = error

    # -- serialisation --------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"status": self.status.value}
        if self.total_sections:
            d["total_sections"] = self.total_sections
        if self.completed_sections:
            d["completed_sections"] = sorted(set(self.completed_sections))
        if self.error:
            d["error"] = self.error
        return d

    @classmethod
    def from_dict(cls, doc_id: str, raw: Any) -> DocState:
        """Decode from the JSON value.  Handles the legacy ``"done"`` string."""
        if isinstance(raw, str):
            # Legacy format: plain string like "done"
            try:
                status = DocStatus(raw)
            except ValueError:
                status = DocStatus.PENDING
            return cls(doc_id=doc_id, status=status)
        if isinstance(raw, dict):
            try:
                status = DocStatus(raw.get("status", "pending"))
            except ValueError:
                status = DocStatus.PENDING
            return cls(
                doc_id=doc_id,
                status=status,
                total_sections=raw.get("total_sections", 0),
                completed_sections=raw.get("completed_sections", []),
                error=raw.get("error"),
            )
        return cls(doc_id=doc_id)

    # -- predicates -----------------------------------------------------------

    @property
    def is_done(self) -> bool:
        return self.status == DocStatus.DONE

    @property
    def is_resumable(self) -> bool:
        return self.status == DocStatus.EXTRACTING and bool(self.completed_sections)

    @property
    def needs_processing(self) -> bool:
        return self.status not in (DocStatus.DONE,)


class ExtractionStateStore:
    """
    Persistent store backed by a single JSON file.

    Usage::

        store = ExtractionStateStore(state_dir)
        doc = store.get("echapter_2022")
        doc.status = DocStatus.EXTRACTING
        store.save()
    """

    def __init__(self, state_dir: Path) -> None:
        self._path = state_dir / "extraction_state.json"
        self._docs: dict[str, DocState] = {}
        self._load()

    # -- persistence ----------------------------------------------------------

    def _load(self) -> None:
        if self._path.exists():
            try:
                raw = json.loads(self._path.read_text())
            except Exception:
                raw = {}
        else:
            raw = {}
        for doc_id, val in raw.items():
            self._docs[doc_id] = DocState.from_dict(doc_id, val)

    def save(self) -> None:
        payload = {doc_id: ds.to_dict() for doc_id, ds in self._docs.items()}
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._path.write_text(json.dumps(payload, indent=2))

    # -- accessors ------------------------------------------------------------

    def get(self, doc_id: str) -> DocState:
        if doc_id not in self._docs:
            self._docs[doc_id] = DocState(doc_id=doc_id)
        return self._docs[doc_id]

    def mark_splitting(self, doc_id: str) -> DocState:
        ds = self.get(doc_id)
        ds.status = DocStatus.SPLITTING
        ds.error = None
        self.save()
        return ds

    def mark_extracting(self, doc_id: str, total_sections: int) -> DocState:
        ds = self.get(doc_id)
        ds.status = DocStatus.EXTRACTING
        ds.total_sections = total_sections
        ds.error = None
        self.save()
        return ds

    def mark_section_done(self, doc_id: str, section_idx: int) -> DocState:
        ds = self.get(doc_id)
        if section_idx not in ds.completed_sections:
            ds.completed_sections.append(section_idx)
        self.save()
        return ds

    def mark_done(self, doc_id: str) -> DocState:
        ds = self.get(doc_id)
        ds.status = DocStatus.DONE
        ds.completed_sections = []  # compact — no longer needed
        ds.total_sections = 0
        ds.error = None
        self.save()
        return ds

    def mark_failed(self, doc_id: str, error: str) -> DocState:
        ds = self.get(doc_id)
        ds.status = DocStatus.FAILED
        ds.error = error[:500]
        self.save()
        return ds

    def reset(self, doc_id: str) -> DocState:
        ds = self.get(doc_id)
        ds.status = DocStatus.PENDING
        ds.total_sections = 0
        ds.completed_sections = []
        ds.error = None
        self.save()
        return ds
