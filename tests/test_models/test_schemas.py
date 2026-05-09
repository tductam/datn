"""Schema validation tests."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from src.models.schemas import Claim, Paper, PaperSource, PaperSummary


def test_paper_creation():
    paper = Paper(
        id="arxiv:2310.11511",
        title="Self-RAG",
        authors=["Asai et al."],
        abstract="Test abstract",
        year=2023,
        source=PaperSource.ARXIV,
    )
    assert paper.id == "arxiv:2310.11511"
    assert paper.source == PaperSource.ARXIV


def test_paper_summary_relevance_bounds():
    with pytest.raises(ValidationError):
        PaperSummary(
            paper_id="paper-1",
            title="Test",
            relevance_score=1.5,
            key_findings=["Finding 1"],
            methodology="Method",
            limitations=["Limit"],
        )


def test_paper_summary_roundtrip(sample_summaries):
    summary = sample_summaries[0]
    data = summary.model_dump_json()
    restored = PaperSummary.model_validate_json(data)
    assert restored.paper_id == summary.paper_id
    assert restored.relevance_score == summary.relevance_score


def test_claim_accepts_composite_percentage_string_values():
    claim = Claim(
        text="Class distribution is 47.8%, 43.3%, 6.1%",
        metric="ratio",
        value="47.8%, 43.3%, 6.1%",
        dataset="DatasetX",
        confidence="high",
    )

    assert claim.value is None
    assert claim.value_candidates == [0.478, 0.433, 0.061]
    assert claim.value_raw == "47.8%, 43.3%, 6.1%"
