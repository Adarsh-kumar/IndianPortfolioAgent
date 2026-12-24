from __future__ import annotations

import os
from collections.abc import Iterator
from functools import lru_cache

from sqlalchemy import Engine, create_engine, event
from sqlalchemy.orm import Session, sessionmaker

from indian_portfolio_agent.store.paths import get_paths


def database_url() -> str:
    """``IPA_DATABASE_URL`` wins (e.g. a Postgres URL later); default is SQLite under data/."""
    url = os.environ.get("IPA_DATABASE_URL")
    if url:
        return url
    data_dir = get_paths().data_dir
    data_dir.mkdir(parents=True, exist_ok=True)
    return f"sqlite:///{(data_dir / 'app.db').resolve()}"


def make_engine(url: str | None = None) -> Engine:
    url = url or database_url()
    engine = create_engine(url, future=True)
    if url.startswith("sqlite"):
        @event.listens_for(engine, "connect")
        def _fk_on(dbapi_conn, _):  # SQLite ignores foreign keys unless asked
            dbapi_conn.execute("PRAGMA foreign_keys=ON")
    return engine


@lru_cache(maxsize=1)
def _default_sessionmaker() -> sessionmaker[Session]:
    return sessionmaker(make_engine(), expire_on_commit=False)


def get_session() -> Iterator[Session]:
    """FastAPI dependency: one session per request."""
    with _default_sessionmaker()() as session:
        yield session
