"""Writer agent tests."""

from __future__ import annotations

from unittest.mock import AsyncMock, patch

import pytest

from src.agents.writer import writer_node
from src.models.schemas import PaperSummary


@pytest.mark.asyncio
async def test_writer_fallback_is_question_aware(sample_state):
    state = dict(sample_state)
    state["research_question"] = "What are robust decoding methods for LLMs?"
    state["subtopics"] = ["Decoding", "Calibration"]
    state["summaries"] = [
        PaperSummary(
            paper_id="p1",
            title="Paper 1",
            year=2025,
            relevance_score=0.86,
            key_findings=["Method X improves robustness"],
            methodology="Method X",
            limitations=["Latency"],
        )
    ]

    with patch("src.agents.writer.get_llm", side_effect=Exception("llm unavailable")):
        result = await writer_node(state)

    report = result["final_report"]
    assert "What are robust decoding methods for LLMs?" in report.raw_markdown
    assert "retrieval-augmented approaches improve factual grounding" not in report.raw_markdown


@pytest.mark.asyncio
async def test_writer_bibliography_uses_summary_year(sample_state):
    state = dict(sample_state)
    state["summaries"] = [
        PaperSummary(
            paper_id="p2",
            title="Paper 2",
            year=2021,
            relevance_score=0.8,
            key_findings=["Finding"],
            methodology="Method",
            limitations=["Limit"],
        )
    ]

    with patch("src.agents.writer.get_llm", side_effect=Exception("llm unavailable")):
        result = await writer_node(state)

    report = result["final_report"]
    assert "| 1 | Paper 2 | 2021 |" in report.raw_markdown


@pytest.mark.asyncio
async def test_writer_normalizes_malformed_bibliography_from_llm(sample_state):
    state = dict(sample_state)
    state["summaries"] = [
        PaperSummary(
            paper_id="p3",
            title="Paper 3",
            year=2024,
            relevance_score=0.9,
            key_findings=["Finding from Paper 3"],
            methodology="Method",
            limitations=["Limit"],
        )
    ]

    malformed_report = """# Research Synthesis Report
## Executive Summary
Summary text

## Annotated Bibliography
#PaperYearKey ContributionRelevance1Paper32024Finding90%

## Methodology Note
Auto-generated.
"""

    mock_llm = AsyncMock()
    mock_llm.ainvoke.return_value = type("Resp", (), {"content": malformed_report})()

    with patch("src.agents.writer.get_llm", return_value=mock_llm):
        result = await writer_node(state)

    report = result["final_report"]
    assert "| # | Paper | Year | Key Contribution | Relevance |" in report.raw_markdown
    assert "#PaperYearKey ContributionRelevance" not in report.raw_markdown


@pytest.mark.asyncio
async def test_writer_filters_out_low_relevance_noise(sample_state):
    state = dict(sample_state)
    state["summaries"] = [
        PaperSummary(
            paper_id="high",
            title="High Relevance Paper",
            year=2025,
            relevance_score=0.88,
            key_findings=["High signal finding"],
            methodology="Method A",
            limitations=["Shared limitation"],
        ),
        PaperSummary(
            paper_id="low1",
            title="Irrelevant Translation Benchmark",
            year=2022,
            relevance_score=0.1,
            key_findings=["Low signal"],
            methodology="Method B",
            limitations=["Unrelated limitation"],
        ),
    ]

    with patch("src.agents.writer.get_llm", side_effect=Exception("llm unavailable")):
        result = await writer_node(state)

    report = result["final_report"]
    assert report.papers_analyzed == 1
    assert "High Relevance Paper" in report.raw_markdown
    assert "Irrelevant Translation Benchmark" not in report.raw_markdown
