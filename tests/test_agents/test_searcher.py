"""Searcher agent tests."""

from __future__ import annotations

from unittest.mock import AsyncMock, patch

import pytest

from src.agents.searcher import searcher_node
from src.models.schemas import Paper, PaperSource, ResearchConfig


@pytest.mark.asyncio
async def test_searcher_reranks_and_filters_noisy_papers(sample_state):
    state = dict(sample_state)
    state["config"] = ResearchConfig(depth="quick", max_papers=5, year_from=2022)
    state["research_question"] = "What are the limitations of time series model in prediction?"
    state["subtopics"] = [
        "time series forecasting limitations",
        "distribution shift and robustness",
        "evaluation benchmarks for time series prediction",
    ]
    state["search_queries"] = ["time series prediction limitations 2023"]
    state["low_confidence_topics"] = []
    state["summaries"] = []

    relevant_1 = Paper(
        id="arxiv:ts-1",
        title="Time Series Prediction under Distribution Shift",
        authors=["A"],
        abstract="Forecasting methods fail under temporal distribution shift and missingness.",
        year=2024,
        source=PaperSource.ARXIV,
    )
    relevant_2 = Paper(
        id="s2:ts-2",
        title="Benchmarking Robust Time Series Forecasting",
        authors=["B"],
        abstract="We compare models for long horizon time series prediction robustness.",
        year=2023,
        source=PaperSource.SEMANTIC_SCHOLAR,
    )
    relevant_3 = Paper(
        id="s2:ts-3",
        title="Limitations of Neural Time Series Models",
        authors=["C"],
        abstract="Neural predictors degrade under distribution shift and concept drift.",
        year=2022,
        source=PaperSource.SEMANTIC_SCHOLAR,
    )
    noisy = Paper(
        id="arxiv:noise-1",
        title="Alibaba Translate Submission for WMT Metrics Task",
        authors=["D"],
        abstract="Machine translation metrics shared task system description.",
        year=2022,
        source=PaperSource.ARXIV,
    )

    with patch("src.agents.searcher.search_arxiv", new=AsyncMock(return_value=[relevant_1, noisy])):
        with patch("src.agents.searcher.search_papers", new=AsyncMock(return_value=[relevant_2, relevant_3])):
            result = await searcher_node(state)

    returned_ids = [paper.id for paper in result["raw_papers"]]

    assert len(result["raw_papers"]) <= 5
    assert "arxiv:noise-1" not in returned_ids
    assert "arxiv:ts-1" in returned_ids
    assert result["search_iterations"] == state["search_iterations"] + 1


@pytest.mark.asyncio
async def test_searcher_uses_non_trivial_per_query_limit_for_many_queries(sample_state):
    state = dict(sample_state)
    state["config"] = ResearchConfig(depth="comprehensive", max_papers=15, year_from=2022)
    state["search_queries"] = [f"query-{idx}" for idx in range(8)]
    state["low_confidence_topics"] = []
    state["summaries"] = []

    with patch("src.agents.searcher.search_arxiv", new=AsyncMock(return_value=[])) as mock_arxiv:
        with patch("src.agents.searcher.search_papers", new=AsyncMock(return_value=[])) as mock_s2:
            await searcher_node(state)

    arxiv_limits = [call.kwargs["max_results"] for call in mock_arxiv.await_args_list]
    s2_limits = [call.kwargs["limit"] for call in mock_s2.await_args_list]

    assert arxiv_limits
    assert s2_limits
    assert min(arxiv_limits) >= 3
    assert min(s2_limits) >= 3


@pytest.mark.asyncio
async def test_searcher_applies_temporal_penalty_to_out_of_scope_papers(sample_state):
    state = dict(sample_state)
    state["config"] = ResearchConfig(depth="quick", max_papers=5, year_from=2020)
    state["research_question"] = "Trends in multi-agent systems in 2024"
    state["question_year_from"] = 2024
    state["question_year_to"] = 2024
    state["question_year_explicit"] = True
    state["search_queries"] = ["multi-agent systems trends"]
    state["low_confidence_topics"] = []
    state["summaries"] = []

    in_scope = Paper(
        id="arxiv:in-scope",
        title="Multi-agent systems trends",
        authors=["A"],
        abstract="This paper studies multi-agent systems trends.",
        year=2024,
        source=PaperSource.ARXIV,
    )
    out_scope = Paper(
        id="arxiv:out-scope",
        title="Multi-agent systems trends",
        authors=["B"],
        abstract="This paper studies multi-agent systems trends.",
        year=2022,
        source=PaperSource.ARXIV,
    )

    with patch("src.agents.searcher.search_arxiv", new=AsyncMock(return_value=[out_scope, in_scope])):
        with patch("src.agents.searcher.search_papers", new=AsyncMock(return_value=[])):
            result = await searcher_node(state)

    assert result["raw_papers"]
    assert result["raw_papers"][0].year == 2024
