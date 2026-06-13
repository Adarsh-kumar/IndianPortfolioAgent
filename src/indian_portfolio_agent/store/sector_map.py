"""
Sector name normalization using an LLM-generated mapping.

Loads data/sector_map.json (raw_name → canonical_name) and provides
a lookup function used by the indexer and retriever.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

_MAP_PATH = Path(__file__).resolve().parents[3] / "data" / "sector_map.json"


@lru_cache(maxsize=1)
def _load_map() -> dict[str, str]:
    if not _MAP_PATH.exists():
        raise FileNotFoundError(
            f"Sector map not found at {_MAP_PATH}. Run: python scripts/normalize_sectors.py"
        )
    return json.loads(_MAP_PATH.read_text(encoding="utf-8"))


def canonical_sector(raw: str) -> str:
    """Return the canonical sector name for a raw label. Falls back to 'Macro Economy'."""
    mapping = _load_map()
    return mapping.get(raw.strip(), "Macro Economy")


def all_canonical_sectors() -> list[str]:
    """Return sorted list of all canonical sector names."""
    mapping = _load_map()
    return sorted(set(mapping.values()))


def reload_map() -> None:
    """Force reload of the sector map (e.g. after re-running normalization)."""
    _load_map.cache_clear()
