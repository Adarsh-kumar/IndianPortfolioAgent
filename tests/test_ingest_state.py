"""Tests for checkpointing and the NITI Aayog data-collection fixes."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from indian_portfolio_agent.cli.ingest import _safe_filename_from_url, resolve_doc_year
from indian_portfolio_agent.store.extraction_state import (
    DocStatus,
    ExtractionStateStore,
)


@pytest.fixture
def store(tmp_path):
    return ExtractionStateStore(tmp_path)


class TestCheckpointing:
    def test_mark_sections_failed_leaves_them_incomplete(self, store):
        store.mark_extracting("doc", total_sections=10)
        store.mark_sections_failed("doc", [3, 4, 5])
        ds = store.get("doc")
        assert set(ds.failed_sections) == {3, 4, 5}
        assert not set(ds.completed_sections) & {3, 4, 5}
        assert store.pending_section_count("doc", 10) == 10

    def test_successful_retry_clears_the_failure(self, store):
        store.mark_extracting("doc", total_sections=10)
        store.mark_sections_failed("doc", [3, 4])
        store.mark_section_done("doc", 3)
        store.clear_failed_sections("doc", [3])
        ds = store.get("doc")
        assert ds.failed_sections == [4]
        assert 3 in ds.completed_sections

    def test_mark_done_preserves_progress(self, store):
        """Wiping completed_sections destroyed the record needed to resume."""
        store.mark_extracting("doc", total_sections=3)
        for i in range(3):
            store.mark_section_done("doc", i)
        store.mark_done("doc")
        ds = store.get("doc")
        assert ds.is_done
        assert sorted(ds.completed_sections) == [0, 1, 2]

    def test_partial_documents_are_resumable(self, store):
        store.mark_extracting("doc", total_sections=10)
        store.mark_section_done("doc", 0)
        store.mark_partial("doc")
        ds = store.get("doc")
        assert ds.status is DocStatus.PARTIAL
        assert ds.is_resumable
        assert ds.needs_processing, "a partial doc must be picked up again"

    def test_pending_count_tracks_remaining_work(self, store):
        store.mark_extracting("doc", total_sections=5)
        store.mark_section_done("doc", 0)
        store.mark_section_done("doc", 1)
        assert store.pending_section_count("doc", 5) == 3


class TestPersistence:
    def test_state_round_trips(self, tmp_path):
        s1 = ExtractionStateStore(tmp_path)
        s1.mark_extracting("doc", total_sections=7)
        s1.mark_section_done("doc", 2)
        s1.mark_sections_failed("doc", [5])

        s2 = ExtractionStateStore(tmp_path)
        ds = s2.get("doc")
        assert ds.status is DocStatus.EXTRACTING
        assert ds.completed_sections == [2]
        assert ds.failed_sections == [5]

    def test_no_temp_files_are_left_behind(self, tmp_path):
        store = ExtractionStateStore(tmp_path)
        store.mark_extracting("doc", total_sections=1)
        assert list(tmp_path.glob("*.tmp*")) == []

    def test_corrupt_state_raises_instead_of_silently_resetting(self, tmp_path):
        """The old loader swallowed the error and wiped all progress."""
        (tmp_path / "extraction_state.json").write_text('{"doc": {"status": "do')
        with pytest.raises(RuntimeError, match="unreadable"):
            ExtractionStateStore(tmp_path)
        assert (tmp_path / "extraction_state.corrupt.json").exists(), "must preserve the file"

    def test_legacy_plain_string_state_is_understood(self, tmp_path):
        (tmp_path / "extraction_state.json").write_text('{"echapter_2022": "done"}')
        assert ExtractionStateStore(tmp_path).get("echapter_2022").is_done


class TestFilenameFromUrl:
    def test_percent_encoding_is_decoded(self):
        """87 of 315 downloads carried %20/%27 into their doc_id."""
        url = "https://niti.gov.in/sites/default/files/2024-01/Transforming%20India%27s%20Gold%20Market.pdf"
        assert _safe_filename_from_url(url) == "Transforming India's Gold Market.pdf"

    def test_query_strings_are_stripped(self):
        url = "https://niti.gov.in/sites/default/files/Report.pdf?download=1"
        assert _safe_filename_from_url(url) == "Report.pdf"

    def test_pdf_suffix_is_ensured(self):
        assert _safe_filename_from_url("https://x.gov.in/files/report").endswith(".pdf")

    def test_path_separators_are_neutralised(self):
        name = _safe_filename_from_url("https://x.gov.in/files/a%2Fb.pdf")
        assert "/" not in name


class TestResolveDocYear:
    def test_standalone_year_in_filename(self):
        year, src = resolve_doc_year(Path("India-Electric-Mobility-Index-2024-Report.pdf"))
        assert (year, src) == (2024, "filename")

    def test_year_embedded_in_a_date_string(self):
        year, src = resolve_doc_year(Path("Waste-Water-ver2_18102022.pdf"))
        assert (year, src) == (2022, "filename")

    def test_url_year_segment_is_used_when_the_filename_has_none(self):
        """243 of 315 NITI PDFs have no year in their name."""
        year, src = resolve_doc_year(
            Path("CCUS-Report.pdf"),
            source_url="https://niti.gov.in/sites/default/files/2026-02/CCUS-Report.pdf",
        )
        assert (year, src) == (2026, "url")

    def test_unresolvable_year_is_reported_as_such(self, tmp_path):
        missing = tmp_path / "Best-Practices.pdf"
        year, src = resolve_doc_year(missing)
        assert (year, src) == (0, "unresolved")

    def test_latest_year_wins_when_several_appear(self):
        year, _ = resolve_doc_year(Path("Report-2020-revised-2024.pdf"))
        assert year == 2024
