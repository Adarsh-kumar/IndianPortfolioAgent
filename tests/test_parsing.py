"""Regression tests for the PDF parsing and section-splitting bugs."""
from __future__ import annotations

from indian_portfolio_agent.parse import pdf as pdfmod
from indian_portfolio_agent.parse import section_splitter as ss
from indian_portfolio_agent.parse.pdf import FontProfile


def profile(body=10.0, headings=(24.0, 14.0, 11.0)) -> FontProfile:
    return FontProfile(
        body_size=body, heading_sizes=list(headings), body_threshold=body * 0.75
    )


class TestHeadingSizeMatching:
    def test_tolerates_median_rounding(self):
        """A block's size is a median across spans; exact float membership missed it."""
        p = profile(headings=(14.0,))
        assert pdfmod._is_heading_size(14.0, p)
        assert pdfmod._is_heading_size(13.8, p), "near-miss must still read as a heading"
        assert not pdfmod._is_heading_size(11.0, p)


class TestRunningHeaderDetection:
    def test_repeated_margin_text_is_furniture(self):
        repeated = frozenset({pdfmod._normalise_margin_text("Economic Survey 2024-25")})
        role = pdfmod._classify_block(
            "Economic Survey 2024-25", 9.0, False, (50, 5, 300, 20), 800.0,
            profile(), repeated,
        )
        assert role == "page_header"

    def test_one_off_title_at_page_top_survives_as_content(self):
        """Chapter titles sit at the top of their first page and were being deleted."""
        role = pdfmod._classify_block(
            "INDUSTRY: MAKING INDIA A MANUFACTURING HUB", 14.0, True,
            (50, 5, 500, 30), 800.0, profile(headings=(24.0, 14.0)), frozenset(),
        )
        assert role == "heading", "a non-repeating top-of-page title is content"

    def test_bare_page_number_in_the_margin_is_furniture(self):
        role = pdfmod._classify_block(
            "287", 9.0, False, (280, 780, 300, 795), 800.0, profile(), frozenset(),
        )
        assert role == "page_footer"

    def test_page_numbering_is_normalised_away(self):
        a = pdfmod._normalise_margin_text("Economic Survey 2024 | 42")
        b = pdfmod._normalise_margin_text("Economic Survey 2024 | 43")
        assert a == b, "per-page numbers must not defeat repetition matching"


class TestFontSampling:
    def test_samples_span_the_whole_document(self):
        """Sampling only the first 60 pages profiles front matter, not the body."""
        idx = pdfmod._sample_page_indices(700, 60)
        assert len(idx) <= 60
        assert max(idx) > 600, "sample must reach the end of a long document"
        assert min(idx) == 0

    def test_short_documents_are_fully_sampled(self):
        assert pdfmod._sample_page_indices(30, 60) == list(range(30))


class TestSectionBreakThreshold:
    def test_near_body_heading_does_not_break_sections(self):
        """echapter_2023: 11.0pt against 10.0pt body produced 851 sections."""
        p = profile(body=10.0, headings=(24.0, 14.0, 11.0))
        breakable = [s for s in p.heading_sizes if s >= p.body_size * ss.SECTION_BREAK_SIZE_RATIO]
        assert 11.0 not in breakable
        assert breakable == [24.0, 14.0]

    def test_clearly_larger_headings_still_break(self):
        p = profile(body=10.0, headings=(24.0, 16.0, 14.0))
        breakable = [s for s in p.heading_sizes if s >= p.body_size * ss.SECTION_BREAK_SIZE_RATIO]
        assert breakable == [24.0, 16.0, 14.0]


class TestMergeSmallSections:
    def _sec(self, heading, n, pages):
        return {"heading": heading, "raw_text": "x" * n, "char_count": n, "page_range": pages}

    def test_merged_heading_is_preserved(self):
        """The merged-away heading was silently dropped along with its label."""
        merged = ss._merge_small_sections(
            [self._sec("GLOSSARY", 50, [1, 1]), self._sec("Chapter 3", 5_000, [2, 9])],
            min_chars=300,
        )
        assert len(merged) == 1
        assert "GLOSSARY" in merged[0]["merged_headings"]

    def test_text_and_pages_are_combined(self):
        merged = ss._merge_small_sections(
            [self._sec("Tiny", 50, [1, 1]), self._sec("Big", 5_000, [2, 9])], min_chars=300
        )
        assert merged[0]["char_count"] == 5_050
        assert merged[0]["page_range"] == [1, 9]

    def test_consecutive_small_sections_chain(self):
        merged = ss._merge_small_sections(
            [self._sec("A", 50, [1, 1]), self._sec("B", 60, [2, 2]),
             self._sec("C", 5_000, [3, 9])],
            min_chars=300,
        )
        assert len(merged) == 1
        assert set(merged[0]["merged_headings"]) == {"A", "B"}

    def test_trailing_small_section_attaches_to_previous(self):
        merged = ss._merge_small_sections(
            [self._sec("Big", 5_000, [1, 5]), self._sec("Tail", 50, [6, 6])], min_chars=300
        )
        assert len(merged) == 1 and "Tail" in merged[0]["merged_headings"]


class TestReadingOrder:
    def _blk(self, x0, y0, x1, y1):
        return {"type": 0, "bbox": (x0, y0, x1, y1)}

    def test_two_column_page_is_read_column_by_column(self):
        page_width = 600.0
        blocks = [
            self._blk(20, 100, 280, 200),   # left top
            self._blk(320, 110, 580, 210),  # right top
            self._blk(20, 300, 280, 400),   # left bottom
            self._blk(320, 310, 580, 410),  # right bottom
        ]
        ordered = pdfmod._sort_reading_order(blocks, page_width)
        xs = [b["bbox"][0] for b in ordered]
        assert xs == [20, 20, 320, 320], "left column must be read before the right"

    def test_single_column_sorts_top_to_bottom(self):
        blocks = [self._blk(20, 300, 580, 400), self._blk(20, 100, 580, 200),
                  self._blk(20, 500, 580, 600), self._blk(20, 700, 580, 800)]
        ordered = pdfmod._sort_reading_order(blocks, 600.0)
        assert [b["bbox"][1] for b in ordered] == [100, 300, 500, 700]
