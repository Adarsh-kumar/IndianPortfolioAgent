"""
The corpus manifest: one row per document, in SQLite (stdlib, no migrations needed).

``published_date`` is when the document became public, which is the date a backtest
may first use it. ``date_basis`` says how we know:

    curated   a release date from a maintained table (spot-check before trusting)
    header    read from the document / listing page itself
    unknown   not determined; a backtest must exclude these documents
"""
from __future__ import annotations

import hashlib
import sqlite3
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

_SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    id             TEXT PRIMARY KEY,
    source         TEXT NOT NULL,
    doc_type       TEXT NOT NULL,
    title          TEXT NOT NULL,
    url            TEXT NOT NULL UNIQUE,
    period_label   TEXT NOT NULL,
    fiscal_year    INTEGER,
    published_date TEXT,
    date_basis     TEXT NOT NULL DEFAULT 'unknown',
    granularity    TEXT NOT NULL DEFAULT 'document',
    tier           TEXT NOT NULL DEFAULT 'core',
    content_type   TEXT NOT NULL DEFAULT 'pdf',
    landing_url    TEXT,
    fetch_mode     TEXT NOT NULL DEFAULT 'auto',
    status         TEXT NOT NULL DEFAULT 'discovered',
    local_path     TEXT,
    sha256         TEXT,
    bytes          INTEGER,
    error          TEXT,
    discovered_at  TEXT NOT NULL,
    fetched_at     TEXT
);
CREATE INDEX IF NOT EXISTS ix_documents_status ON documents(source, status);
CREATE INDEX IF NOT EXISTS ix_documents_sha ON documents(sha256);
"""


@dataclass(frozen=True)
class DocRef:
    """A document found by a source adapter, before it is downloaded."""

    source: str
    doc_type: str
    title: str
    url: str
    period_label: str
    fiscal_year: int | None = None
    published_date: str | None = None  # ISO date
    date_basis: str = "unknown"
    granularity: str = "document"  # "volume" | "chapter" | "document"
    tier: str = "core"  # "core" = narrative/summary; "detail" = bulk per-ministry/notification files
    content_type: str = "pdf"  # "pdf" | "html"
    landing_url: str | None = None  # page the document was found on (provenance)
    # "auto" = the downloader may fetch it; "manual" = the host runs bot-defense that scripts must not
    # bypass, so the user downloads it in a browser and registers it (see `export-manual`).
    fetch_mode: str = "auto"
    extra: dict = field(default_factory=dict, compare=False, hash=False)

    @property
    def id(self) -> str:
        return hashlib.sha1(self.url.encode()).hexdigest()[:16]


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class Manifest:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.path)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(_SCHEMA)
        cols = {r["name"] for r in self.db.execute("PRAGMA table_info(documents)")}
        for col, ddl in (("tier", "TEXT NOT NULL DEFAULT 'core'"), ("content_type", "TEXT NOT NULL DEFAULT 'pdf'"),
                         ("landing_url", "TEXT"), ("fetch_mode", "TEXT NOT NULL DEFAULT 'auto'")):
            if col not in cols:  # manifest created before this column existed
                self.db.execute(f"ALTER TABLE documents ADD COLUMN {col} {ddl}")

    def close(self) -> None:
        self.db.close()

    def add_discovered(self, refs: Iterable[DocRef]) -> tuple[int, int]:
        """Insert new documents; refresh metadata of known ones. Returns (new, known)."""
        new = known = 0
        for r in refs:
            exists = self.db.execute("SELECT 1 FROM documents WHERE url=?", (r.url,)).fetchone() is not None
            self.db.execute(
                """INSERT INTO documents (id, source, doc_type, title, url, period_label,
                       fiscal_year, published_date, date_basis, granularity, tier, content_type,
                       landing_url, fetch_mode, discovered_at)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                   ON CONFLICT(url) DO UPDATE SET
                       doc_type=excluded.doc_type, title=excluded.title,
                       period_label=excluded.period_label, fiscal_year=excluded.fiscal_year,
                       published_date=excluded.published_date, date_basis=excluded.date_basis,
                       granularity=excluded.granularity, tier=excluded.tier,
                       content_type=excluded.content_type, landing_url=excluded.landing_url,
                       fetch_mode=excluded.fetch_mode""",
                (r.id, r.source, r.doc_type, r.title, r.url, r.period_label, r.fiscal_year,
                 r.published_date, r.date_basis, r.granularity, r.tier, r.content_type, r.landing_url, r.fetch_mode, _now()),
            )
            known += exists
            new += not exists
        self.db.commit()
        return new, known

    def known_landing_urls(self) -> set[str]:
        """Pages already turned into documents, so a re-run does not fetch them again."""
        return {r[0] for r in self.db.execute("SELECT landing_url FROM documents WHERE landing_url IS NOT NULL")}

    def pending(self, *, source: str | None = None, limit: int | None = None,
                retry_failed: bool = False, tiers: tuple[str, ...] = ("core", "detail")) -> list[sqlite3.Row]:
        statuses = ("discovered", "failed") if retry_failed else ("discovered",)
        q = f"SELECT * FROM documents WHERE fetch_mode='auto' AND status IN ({','.join('?' * len(statuses))})"
        args: list = list(statuses)
        q += f" AND tier IN ({','.join('?' * len(tiers))})"
        args += list(tiers)
        if source:
            q += " AND source=?"
            args.append(source)
        q += " ORDER BY fiscal_year DESC, url"
        if limit:
            q += f" LIMIT {int(limit)}"
        return list(self.db.execute(q, args))

    def manual_documents(
        self, *, source: str | None = None, only_missing: bool = True,
        tiers: tuple[str, ...] = ("core", "detail"),
    ) -> list[sqlite3.Row]:
        q = f"SELECT * FROM documents WHERE fetch_mode='manual' AND tier IN ({','.join('?' * len(tiers))})"
        args: list = list(tiers)
        if only_missing:
            q += " AND status!='downloaded'"
        if source:
            q += " AND source=?"
            args.append(source)
        return list(self.db.execute(q + " ORDER BY source, fiscal_year DESC, url", args))

    def mark_downloaded(self, doc_id: str, *, local_path: str, sha256: str, size: int) -> None:
        self.db.execute(
            "UPDATE documents SET status='downloaded', local_path=?, sha256=?, bytes=?, error=NULL, fetched_at=? WHERE id=?",
            (local_path, sha256, size, _now(), doc_id),
        )
        self.db.commit()

    def mark_failed(self, doc_id: str, error: str, *, blocked: bool = False) -> None:
        self.db.execute(
            "UPDATE documents SET status=?, error=?, fetched_at=? WHERE id=?",
            ("blocked" if blocked else "failed", error[:500], _now(), doc_id),
        )
        self.db.commit()

    def stats(self) -> list[sqlite3.Row]:
        return list(self.db.execute(
            """SELECT source, status, COUNT(*) AS n, COALESCE(SUM(bytes),0) AS bytes,
                      SUM(published_date IS NULL) AS undated
               FROM documents GROUP BY source, status ORDER BY source, status"""
        ))

    def coverage(self) -> list[sqlite3.Row]:
        return list(self.db.execute(
            """SELECT source, fiscal_year, COUNT(*) AS n,
                      SUM(status='downloaded') AS downloaded, MAX(published_date) AS published
               FROM documents GROUP BY source, fiscal_year ORDER BY source, fiscal_year"""
        ))
