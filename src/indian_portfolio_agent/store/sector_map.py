"""
Sector name normalization using an LLM-generated mapping.

Loads data/sector_map.json (raw_name → canonical_name) and provides
a lookup function used by the indexer and retriever.
"""
from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

_MAP_PATH = Path(__file__).resolve().parents[3] / "data" / "sector_map.json"

# Label for sectors the map does not cover.  Deliberately NOT a real sector:
# the previous fallback silently filed unknown labels under "Macro Economy",
# which corrupts a live sector's dossier instead of surfacing the gap.
UNMAPPED_SECTOR = "Unmapped"


def _normalise_key(raw: str) -> str:
    """Normalise a sector label for lookup: case, whitespace, punctuation."""
    text = raw.strip().lower()
    text = re.sub(r"[&/]", " and ", text)
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


@lru_cache(maxsize=1)
def _load_map() -> dict[str, str]:
    if not _MAP_PATH.exists():
        raise FileNotFoundError(
            f"Sector map not found at {_MAP_PATH}. Run: python scripts/normalize_sectors.py"
        )
    return json.loads(_MAP_PATH.read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def _normalised_map() -> dict[str, str]:
    """Lookup table keyed on normalised labels."""
    table: dict[str, str] = {}
    for raw, canon in _load_map().items():
        table.setdefault(_normalise_key(raw), canon)
    # Canonical names must resolve to themselves even if never seen as a raw label.
    for canon in set(_load_map().values()):
        table.setdefault(_normalise_key(canon), canon)
    return table


def canonical_sector(raw: str) -> str:
    """Return the canonical sector name for a raw label.

    Matching is case- and punctuation-insensitive.  Unknown labels return
    ``UNMAPPED_SECTOR`` rather than being folded into a real sector — run
    ``scripts/normalize_sectors.py`` to extend the map.
    """
    if not raw or not raw.strip():
        return UNMAPPED_SECTOR
    return _normalised_map().get(_normalise_key(raw), UNMAPPED_SECTOR)


def unmapped_sectors(raw_labels: list[str]) -> list[str]:
    """Return the labels that the sector map does not cover."""
    table = _normalised_map()
    return sorted({
        label for label in raw_labels
        if label and label.strip() and _normalise_key(label) not in table
    })


def all_canonical_sectors() -> list[str]:
    """Return sorted list of all canonical sector names."""
    mapping = _load_map()
    return sorted(set(mapping.values()))


def reload_map() -> None:
    """Force reload of the sector map (e.g. after re-running normalization)."""
    _load_map.cache_clear()
    _normalised_map.cache_clear()
