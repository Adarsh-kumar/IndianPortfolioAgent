"""
Offline exporter distilling ChromaDB Economic Survey ``structured_records``
into ``data/economic_survey_sentiment.yaml``.
"""
from __future__ import annotations

from pathlib import Path

from indian_portfolio_agent.analysis.survey_sentiment import (
    SurveySectorSentiment,
    compile_survey_sentiment_from_records,
    save_survey_sentiment,
)
from indian_portfolio_agent.graph.nodes import open_records_collection


def export_survey_sentiment_from_chromadb(
    dest_path: Path,
    *,
    collection=None,
) -> dict[str, SurveySectorSentiment]:
    """Read Economic Survey records from ChromaDB and write aggregated YAML sentiment."""
    col = collection or open_records_collection()
    res = col.get(include=["metadatas"])
    metas = res.get("metadatas") or []
    sentiments = compile_survey_sentiment_from_records(metas)
    save_survey_sentiment(sentiments, dest_path)
    return sentiments
