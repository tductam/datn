"""Critic agent tests."""

from __future__ import annotations

from unittest.mock import patch

import pytest

from src.agents.critic import critic_node
from src.models.schemas import Claim, PaperSummary


@pytest.mark.asyncio
async def test_critic_fallback_detects_contradiction(sample_state):
    state = dict(sample_state)
    state["subtopics"] = ["PopQA accuracy"]
    state["summaries"] = [
        PaperSummary(
            paper_id="a",
            title="Paper A",
            year=2024,
            relevance_score=0.9,
            key_findings=["A"],
            methodology="M",
            limitations=[],
            claims=[
                Claim(
                    text="Accuracy is 72 on PopQA",
                    metric="accuracy",
                    value=72.0,
                    dataset="PopQA",
                    confidence="high",
                )
            ],
        ),
        PaperSummary(
            paper_id="b",
            title="Paper B",
            year=2024,
            relevance_score=0.91,
            key_findings=["B"],
            methodology="M",
            limitations=[],
            claims=[
                Claim(
                    text="Accuracy is 88 on PopQA",
                    metric="accuracy",
                    value=88.0,
                    dataset="PopQA",
                    confidence="high",
                )
            ],
        ),
    ]

    with patch("src.agents.critic._call_critic_llm", side_effect=Exception("llm unavailable")):
        result = await critic_node(state)

    assert result["critique_iterations"] == 1
    assert result["contradictions"]
    assert 0.0 <= result["confidence_score"] <= 1.0


@pytest.mark.asyncio
async def test_critic_approves_at_max_retry(sample_state):
    state = dict(sample_state)
    state["summaries"] = []
    state["subtopics"] = ["topic 1"]
    state["critique_iterations"] = 3

    result = await critic_node(state)
    assert result["critic_approved"] is True
