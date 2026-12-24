"""Regression tests for the extraction data-loss bugs.

Baseline before these fixes: 81 of 254 batches (32%) returned zero records and
were checkpointed as complete.  The root causes were a 4,096-token ceiling that
truncated responses, and a JSON parser that reported failure as "no records".
"""
from __future__ import annotations

import pytest

from indian_portfolio_agent.parse import structured_extractor as se


class TestParseLlmJson:
    def test_unreadable_response_is_a_failure_not_an_empty_result(self):
        """The bug that made a third of the corpus vanish silently."""
        parsed = se._parse_llm_json("I'm sorry, I can't help with that.")
        assert parsed.records == []
        assert parsed.ok is False, "unparseable output must not look like 'no records'"

    def test_genuinely_empty_response_is_a_success(self):
        parsed = se._parse_llm_json('{"records": []}')
        assert parsed.records == []
        assert parsed.ok is True

    def test_empty_string_is_a_failure(self):
        assert se._parse_llm_json("").ok is False

    def test_plain_object(self):
        parsed = se._parse_llm_json('{"records": [{"sector": "Pharma"}]}')
        assert parsed.ok and len(parsed.records) == 1

    def test_markdown_fenced_json(self):
        parsed = se._parse_llm_json('```json\n{"records": [{"sector": "Agri"}]}\n```')
        assert parsed.ok and parsed.records[0]["sector"] == "Agri"

    def test_prose_wrapped_json(self):
        parsed = se._parse_llm_json('Sure!\n{"records": [{"sector": "IT"}]}\nHope that helps.')
        assert parsed.ok and len(parsed.records) == 1

    def test_bare_list_is_accepted(self):
        parsed = se._parse_llm_json('[{"sector": "Steel"}]')
        assert parsed.ok and len(parsed.records) == 1

    def test_non_dict_entries_are_dropped(self):
        parsed = se._parse_llm_json('{"records": [{"sector": "X"}, "junk", null]}')
        assert parsed.records == [{"sector": "X"}]


class TestSalvageTruncated:
    def test_recovers_complete_objects_and_flags_truncation(self):
        raw = ('{"records": [{"sector": "Pharma", "policy_area": "PLI"}, '
               '{"sector": "Agri", "policy_area": "PM-KISAN"}, {"sector": "Ban')
        parsed = se._parse_llm_json(raw, truncated=True)
        assert len(parsed.records) == 2, "complete records before the cut must survive"
        assert parsed.truncated is True
        assert parsed.ok is False, "truncation must trigger a re-run of the remainder"

    def test_braces_and_quotes_inside_strings_do_not_confuse_the_scan(self):
        raw = '{"records": [{"context": "a } brace \\" and {more}", "sector": "X"}, {"sec'
        assert len(se._salvage_records(raw)) == 1

    def test_no_records_key_salvages_nothing(self):
        assert se._salvage_records('{"other": [1,2,3]}') == []


class TestSplitLargeText:
    def test_every_window_carries_its_section_header(self):
        """Without this, records from windows 2+ were attributed to batch[0]."""
        parts = se._split_large_text("A" * 40_000, "INDUSTRY: MAKING INDIA A HUB")
        assert len(parts) > 1
        assert all(p.startswith("=== SECTION: INDUSTRY: MAKING INDIA A HUB ===") for p in parts)

    def test_short_text_is_a_single_headed_part(self):
        parts = se._split_large_text("short body", "HEADING")
        assert parts == ["=== SECTION: HEADING ===\nshort body"]

    def test_windows_overlap_so_content_is_not_lost_at_the_seam(self):
        parts = se._split_large_text("".join(str(i % 10) for i in range(40_000)), "H")
        bodies = [p.split("===\n", 1)[1] for p in parts]
        assert bodies[0][-se.OVERLAP_CHARS:] in bodies[1]


class TestBuildBatches:
    def test_sizing_accounts_for_section_headers(self):
        target = 16_000
        sections = [
            {"heading": "H" * 500, "raw_text": "x" * 3_000, "char_count": 3_000}
            for _ in range(10)
        ]
        for batch in se.build_batches(sections, target_chars=target):
            formatted = len(se._format_batch_text(batch))
            # One oversized section may exceed alone; multi-section batches must not.
            if len(batch) > 1:
                assert formatted <= target, f"batch overflowed budget: {formatted}"

    def test_all_sections_are_present_exactly_once(self):
        sections = [
            {"heading": f"H{i}", "raw_text": "x" * 2_000, "char_count": 2_000}
            for i in range(25)
        ]
        batched = [s for b in se.build_batches(sections) for s in b]
        assert len(batched) == 25


class TestDedupe:
    def test_distinct_policies_sharing_a_policy_area_are_kept(self):
        """The old (sector, policy_area, year) key discarded real records."""
        records = [
            {"sector": "Infra", "policy_area": "NIP", "proposal": "Rs 100 cr", "year": 2023},
            {"sector": "Infra", "policy_area": "NIP", "proposal": "Rs 500 cr rail", "year": 2023},
        ]
        assert len(se.dedupe_records(records)) == 2

    def test_exact_duplicates_are_removed(self):
        record = {"sector": "Infra", "policy_area": "NIP", "proposal": "Rs 100 cr",
                  "year": 2023, "source_heading": "INFRASTRUCTURE"}
        assert len(se.dedupe_records([record, dict(record)])) == 1

    def test_same_policy_from_different_sections_keeps_both_citations(self):
        """Collapsing these would silently discard one record's page provenance."""
        base = {"sector": "Infra", "policy_area": "NIP", "proposal": "Rs 100 cr", "year": 2023}
        a = {**base, "source_heading": "CHAPTER 5", "source_pages": [100, 102]}
        b = {**base, "source_heading": "CHAPTER 9", "source_pages": [300, 305]}
        assert len(se.dedupe_records([a, b])) == 2


class TestShouldSkipSection:
    def test_skips_short_sections(self):
        assert se.should_skip_section({"char_count": 50, "heading": "Real Content"})

    def test_skips_front_and_back_matter(self):
        assert se.should_skip_section({"char_count": 5_000, "heading": "ANNEXURE II"})
        assert se.should_skip_section({"char_count": 5_000, "heading": "Table of Contents"})

    def test_skips_non_content_hidden_in_merged_headings(self):
        """After merging, a section's own heading comes from its successor."""
        section = {"char_count": 5_000, "heading": "Chapter 3",
                   "merged_headings": ["GLOSSARY OF TERMS"]}
        assert se.should_skip_section(section)

    def test_keeps_real_content(self):
        assert not se.should_skip_section({"char_count": 5_000, "heading": "INDUSTRY"})


class TestNarrowPageRange:
    def test_narrows_to_the_pages_around_the_quote(self):
        section = {
            "page_range": [10, 60],
            "raw_text": (
                "[page 10]\n" + "filler " * 200
                + "[page 42]\nPLI scheme outlay of Rs 6,940 crore for bulk drugs was approved\n"
                + "[page 43]\n" + "more " * 200
            ),
        }
        record = {"key_statistics": "PLI scheme outlay of Rs 6,940 crore for bulk drugs was approved"}
        assert se.narrow_page_range(record, section) == [42, 43]

    def test_falls_back_to_the_section_range_when_the_quote_is_not_found(self):
        section = {"page_range": [10, 60], "raw_text": "[page 10]\nunrelated text"}
        record = {"key_statistics": "a statistic that does not appear in the source at all"}
        assert se.narrow_page_range(record, section) == [10, 60]

    def test_ignores_na_and_short_fields(self):
        section = {"page_range": [1, 5], "raw_text": "[page 1]\ntext"}
        assert se.narrow_page_range({"key_statistics": "N/A"}, section) == [1, 5]


class TestMaxTokens:
    def test_ceiling_is_high_enough_for_a_full_batch(self):
        """4_096 truncated a 16K-char batch; that was the primary data loss."""
        assert se.MAX_TOKENS_PER_CALL >= 16_000
        assert se.MAX_TOKENS_PER_CALL > se.BATCH_TARGET_CHARS / 4
