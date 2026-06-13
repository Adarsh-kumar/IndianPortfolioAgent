from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from indian_portfolio_agent.config import get_settings


@dataclass(frozen=True)
class RepoPaths:
    data_dir: Path
    raw_dir: Path
    parsed_dir: Path
    structured_dir: Path
    state_dir: Path
    outputs_dir: Path


def get_paths() -> RepoPaths:
    s = get_settings()
    data_dir = Path(s.data_dir)
    outputs_dir = Path(s.outputs_dir)
    return RepoPaths(
        data_dir=data_dir,
        raw_dir=data_dir / "raw",
        parsed_dir=data_dir / "parsed",
        structured_dir=data_dir / "structured",
        state_dir=data_dir / "state",
        outputs_dir=outputs_dir,
    )


def ensure_dirs() -> RepoPaths:
    p = get_paths()
    p.data_dir.mkdir(parents=True, exist_ok=True)
    p.raw_dir.mkdir(parents=True, exist_ok=True)
    p.parsed_dir.mkdir(parents=True, exist_ok=True)
    p.structured_dir.mkdir(parents=True, exist_ok=True)
    p.state_dir.mkdir(parents=True, exist_ok=True)
    p.outputs_dir.mkdir(parents=True, exist_ok=True)
    return p

