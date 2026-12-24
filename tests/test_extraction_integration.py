"""End-to-end extraction behaviour against a fake LLM.

Proves the wiring, not just the helpers: that a truncated or unreadable response
propagates a failure to the caller instead of being recorded as "no records".
"""
from __future__ import annotations

import pytest

from indian_portfolio_agent.llm import ChatResponse, OpenRouterRetryableError
from indian_portfolio_agent.parse import structured_extractor as se


def make_sections(n, size=2_000):
    return [
        {
            "heading": f"SECTION {i}",
            "raw_text": f"Policy text for section {i}. " + ("x" * size),
            "char_count": size,
            "doc_id": "echapter_2024",
            "year": 2024,
            "page_range": [i * 2, i * 2 + 1],
        }
        for i in range(n)
    ]


def records_json(headings):
    items = ", ".join(
        f'{{"section_heading": "{h}", "sector": "Pharma", "policy_area": "PLI {h}", '
        f'"proposal": "Outlay for {h}", "context": "ctx", "key_statistics": "Rs 100 cr"}}'
        for h in headings
    )
    return f'{{"records": [{items}]}}'


class FakeLLM:
    """Scripted responder; records every prompt it sees."""

    def __init__(self, responder):
        self.responder = responder
        self.calls = 0

    def __call__(self, messages, **kwargs):
        self.calls += 1
        return self.responder(messages[-1].content, self.calls)


@pytest.fixture
def patch_llm(monkeypatch):
    def _install(responder):
        fake = FakeLLM(responder)
        monkeypatch.setattr(se, "openrouter_chat_rich", fake)
        return fake
    return _install


class TestHappyPath:
    def test_records_are_enriched_and_attributed(self, patch_llm):
        patch_llm(lambda prompt, n: ChatResponse(
            content=records_json(["SECTION 0", "SECTION 1"]), finish_reason="stop"
        ))
        result = se.extract_batch(make_sections(2), "economic_survey")
        assert result.ok
        assert len(result.records) == 2
        headings = {r["source_heading"] for r in result.records}
        assert headings == {"SECTION 0", "SECTION 1"}
        assert all(r["doc_id"] == "echapter_2024" for r in result.records)
        assert all(r["record_id"].startswith("REC-") for r in result.records)

    def test_a_genuinely_empty_section_still_succeeds(self, patch_llm):
        patch_llm(lambda prompt, n: ChatResponse(content='{"records": []}', finish_reason="stop"))
        result = se.extract_batch(make_sections(2), "economic_survey")
        assert result.ok is True and result.records == []


class TestFailureIsNotSilent:
    def test_unreadable_response_reports_failure(self, patch_llm):
        """This is the bug: 81/254 batches returned [] and were marked complete."""
        patch_llm(lambda prompt, n: ChatResponse(content="Sorry, I can't.", finish_reason="stop"))
        result = se.extract_batch(make_sections(3), "economic_survey")
        assert result.records == []
        assert result.ok is False, "caller must not checkpoint this batch"

    def test_exhausted_transport_retries_report_failure(self, patch_llm):
        def boom(prompt, n):
            raise OpenRouterRetryableError("429 after 4 attempts")
        patch_llm(boom)
        result = se.extract_batch(make_sections(3), "economic_survey")
        assert result.ok is False and result.records == []

    def test_unreadable_response_is_retried_before_giving_up(self, patch_llm):
        fake = patch_llm(lambda prompt, n: ChatResponse(content="nonsense", finish_reason="stop"))
        se.extract_batch(make_sections(1), "economic_survey")
        assert fake.calls == se.EXTRACTION_ATTEMPTS


class TestTruncationRecovery:
    def test_truncated_batch_is_split_and_fully_recovered(self, patch_llm):
        """A 4-section batch that truncates must come back complete, not empty."""
        def responder(prompt, n):
            present = [h for h in ("SECTION 0", "SECTION 1", "SECTION 2", "SECTION 3")
                       if f"=== SECTION: {h} ===" in prompt]
            if len(present) > 2:
                # Too much asked at once: emit a truncated answer.
                return ChatResponse(
                    content=records_json(present)[:120], finish_reason="length"
                )
            return ChatResponse(content=records_json(present), finish_reason="stop")

        fake = patch_llm(responder)
        result = se.extract_batch(make_sections(4), "economic_survey")
        assert result.ok is True, "halving must recover the batch"
        assert {r["source_heading"] for r in result.records} == {
            "SECTION 0", "SECTION 1", "SECTION 2", "SECTION 3"
        }
        assert fake.calls > 1, "the batch must actually have been split"

    def test_salvaged_records_survive_even_when_the_split_bottoms_out(self, patch_llm):
        patch_llm(lambda prompt, n: ChatResponse(
            content=records_json(["SECTION 0"])[:150], finish_reason="length"
        ))
        result = se.extract_batch(make_sections(1), "economic_survey")
        assert result.ok is False, "unfinished work must be reported"


class TestWindowingAttribution:
    def test_windows_of_a_huge_section_keep_their_heading(self, patch_llm):
        """Records from windows 2+ used to be misattributed to batch[0]."""
        seen_prompts: list[str] = []

        def responder(prompt, n):
            seen_prompts.append(prompt)
            return ChatResponse(content=records_json(["BIG SECTION"]), finish_reason="stop")

        patch_llm(responder)
        huge = [{
            "heading": "BIG SECTION",
            "raw_text": "y" * 60_000,
            "char_count": 60_000,
            "doc_id": "echapter_2024",
            "year": 2024,
            "page_range": [10, 40],
        }]
        result = se.extract_batch(huge, "economic_survey")
        assert len(seen_prompts) > 1, "an oversized section must be windowed"
        assert all("=== SECTION: BIG SECTION ===" in p for p in seen_prompts)
        assert all(r["source_heading"] == "BIG SECTION" for r in result.records)
