"""Summarizer agent tests."""

from __future__ import annotations

from unittest.mock import AsyncMock, patch

import pytest

from src.agents.summarizer import summarizer_node
from src.models.schemas import SummarizerOutput


@pytest.mark.asyncio
async def test_summarizer_generates_parallel_summaries(sample_state):
    state = dict(sample_state)
    state["new_papers"] = state["raw_papers"][:2]
    state["summaries"] = []

    outputs = [
        SummarizerOutput(
            relevance_score=0.81,
            key_findings=["Finding A"],
            methodology="Method A",
            limitations=["Limit A"],
            datasets_used=["Dataset A"],
            claims=[],
        ),
        SummarizerOutput(
            relevance_score=0.76,
            key_findings=["Finding B"],
            methodology="Method B",
            limitations=["Limit B"],
            datasets_used=["Dataset B"],
            claims=[],
        ),
    ]

    with patch("src.agents.summarizer._call_summarizer_llm", side_effect=outputs):
        with patch("src.agents.summarizer.load_pdf", new=AsyncMock(return_value="")):
            with patch("src.agents.summarizer.embed_and_store", return_value=None):
                result = await summarizer_node(state)

    assert len(result["summaries"]) == 2
    assert all(summary.year is not None for summary in result["summaries"])


@pytest.mark.asyncio
async def test_summarizer_fallback_when_llm_fails(sample_state):
    state = dict(sample_state)
    state["new_papers"] = state["raw_papers"][:1]
    state["summaries"] = []

    with patch("src.agents.summarizer._call_summarizer_llm", side_effect=Exception("llm down")):
        with patch("src.agents.summarizer.load_pdf", new=AsyncMock(return_value="")):
            with patch("src.agents.summarizer.embed_and_store", return_value=None):
                result = await summarizer_node(state)

    assert len(result["summaries"]) == 1
    assert result["summaries"][0].key_findings
