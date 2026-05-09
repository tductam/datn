"""Planner agent tests."""

from __future__ import annotations

from unittest.mock import patch

import pytest

from src.agents.planner import planner_node


@pytest.mark.asyncio
async def test_planner_generates_queries(sample_state, mock_llm, mock_planner_response):
    mock_llm.ainvoke.return_value = mock_planner_response

    with patch("src.agents.planner.get_llm", return_value=mock_llm):
        result = await planner_node(sample_state)

    assert len(result["subtopics"]) >= 3
    assert len(result["search_queries"]) >= 2


@pytest.mark.asyncio
async def test_planner_fallback_on_invalid_json(sample_state, mock_llm):
    response = type("Resp", (), {"content": "not-json"})()
    mock_llm.ainvoke.return_value = response

    with patch("src.agents.planner.get_llm", return_value=mock_llm):
        result = await planner_node(sample_state)

    assert result["subtopics"]
    assert result["search_queries"]


@pytest.mark.asyncio
async def test_planner_extracts_explicit_year_range(sample_state, mock_llm, mock_planner_response):
    state = dict(sample_state)
    state["research_question"] = "What are the main trends in multi-agent systems from 2023 to 2024?"
    mock_llm.ainvoke.return_value = mock_planner_response

    with patch("src.agents.planner.get_llm", return_value=mock_llm):
        result = await planner_node(state)

    assert result["question_year_from"] == 2023
    assert result["question_year_to"] == 2024
    assert result["question_year_explicit"] is True
