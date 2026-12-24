from __future__ import annotations

import pytest

from indian_portfolio_agent.config import settings as settings_module


@pytest.fixture(autouse=True)
def _isolate_storage_dirs(tmp_path_factory, monkeypatch):
    """Ensure no test ever reads or writes the real ``data/`` or ``outputs/`` directories."""
    s = settings_module.get_settings()
    base = tmp_path_factory.mktemp("ipa_storage")
    data_dir = base / "data"
    outputs_dir = base / "outputs"
    data_dir.mkdir(parents=True, exist_ok=True)
    outputs_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(s, "data_dir", str(data_dir))
    monkeypatch.setattr(s, "outputs_dir", str(outputs_dir))
