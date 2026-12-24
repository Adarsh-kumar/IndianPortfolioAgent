"""Tests for sector normalisation and the hybrid dossier retrieval."""
from __future__ import annotations

import json

import pytest

from indian_portfolio_agent.retrieve import dossier as dm
from indian_portfolio_agent.store import sector_map as sm


class TestSectorMap:
    def test_lookup_is_case_and_punctuation_insensitive(self):
        assert sm.canonical_sector("pharmaceuticals") == "Pharmaceuticals"
        assert sm.canonical_sector("  Healthcare  ") == "Healthcare"
        assert sm.canonical_sector("BANKING & FINANCE") == "Banking & Finance"
        assert sm.canonical_sector("Banking and Finance") == "Banking & Finance"

    def test_unknown_labels_are_flagged_not_silently_rebucketed(self):
        """The old fallback filed unknowns under a real sector, corrupting it."""
        result = sm.canonical_sector("Zorbtronic Widget Manufacturing")
        assert result == sm.UNMAPPED_SECTOR
        assert result != "Macro Economy"

    def test_blank_input_is_unmapped(self):
        assert sm.canonical_sector("") == sm.UNMAPPED_SECTOR
        assert sm.canonical_sector("   ") == sm.UNMAPPED_SECTOR

    def test_unmapped_sectors_reports_the_gap(self):
        gaps = sm.unmapped_sectors(["Pharmaceuticals", "Totally Made Up Sector"])
        assert gaps == ["Totally Made Up Sector"]


class FakeCollection:
    """Minimal stand-in for a Chroma collection."""

    def __init__(self, records, *, query_fails=False):
        self._records = records
        self.query_fails = query_fails
        self.query_calls = 0

    def get(self, where=None, include=None, ids=None):
        return {
            "ids": [r["record_id"] for r in self._records],
            "metadatas": [{"full_record": json.dumps(r)} for r in self._records],
        }

    def query(self, query_texts=None, where=None, n_results=10, include=None):
        self.query_calls += 1
        if self.query_fails:
            raise RuntimeError("index unavailable")
        ids = [r["record_id"] for r in self._records][:n_results]
        return {"ids": [ids]}


def make_records(n, years=(2022, 2023, 2024, 2025, 2026), text_len=800):
    return [
        {
            "record_id": f"REC-{i:04d}",
            "sector": "Banking",
            "policy_area": f"Scheme {i}",
            "proposal": "P" * text_len,
            "context": "C" * text_len,
            "key_statistics": "Rs 100 crore" if i % 2 else "N/A",
            "year": years[i % len(years)],
            "doc_type": "economic_survey",
        }
        for i in range(n)
    ]


class TestDossierBudget:
    def test_small_sector_is_returned_whole_without_ranking(self):
        col = FakeCollection(make_records(5))
        text, records = dm.retrieve_sector_dossier("Banking & Finance", col)
        assert len(records) == 5
        assert col.query_calls == 0, "no need to rank when everything fits"
        assert "NOTE:" not in text

    def test_large_sector_is_capped(self):
        """Banking & Finance rendered ~233K chars — roughly 58K tokens — unbounded."""
        col = FakeCollection(make_records(400))
        text, records = dm.retrieve_sector_dossier(
            "Banking & Finance", col, max_chars=60_000
        )
        assert len(text) <= 62_000
        assert len(records) < 400
        assert "NOTE:" in text, "truncation must be declared to the reasoning model"

    def test_ranking_uses_the_vector_index(self):
        col = FakeCollection(make_records(400))
        dm.retrieve_sector_dossier("Banking & Finance", col, max_chars=60_000)
        assert col.query_calls == 1, "embeddings must actually be used for ranking"

    def test_every_year_survives_truncation(self):
        """Chronological trajectory is the whole point of the dossier."""
        col = FakeCollection(make_records(400))
        _, records = dm.retrieve_sector_dossier(
            "Banking & Finance", col, max_chars=30_000
        )
        assert {r["year"] for r in records} == {2022, 2023, 2024, 2025, 2026}

    def test_records_are_chronologically_ordered(self):
        col = FakeCollection(make_records(400))
        _, records = dm.retrieve_sector_dossier("Banking & Finance", col, max_chars=40_000)
        years = [r["year"] for r in records]
        assert years == sorted(years)

    def test_falls_back_gracefully_when_ranking_is_unavailable(self):
        col = FakeCollection(make_records(200), query_fails=True)
        text, records = dm.retrieve_sector_dossier(
            "Banking & Finance", col, max_chars=40_000
        )
        assert records, "a failed ranking must not empty the dossier"
        assert len(text) <= 42_000

    def test_empty_sector_reports_no_records(self):
        col = FakeCollection([])
        text, records = dm.retrieve_sector_dossier("Nonexistent", col)
        assert records == [] and "No records found" in text


class TestEvidenceScoring:
    def test_records_with_hard_numbers_score_higher(self):
        rich = {"key_statistics": "Rs 6,940 crore", "prior_execution_status": "53 approved"}
        thin = {"key_statistics": "N/A", "prior_execution_status": "N/A"}
        assert dm._evidence_score(rich) > dm._evidence_score(thin)
