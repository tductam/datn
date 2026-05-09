"""Critic agent tests."""

from __future__ import annotations

from unittest.mock import patch

import pytest

from src.agents.critic import critic_node
from src.models.schemas import Claim, CriticOutput, PaperSummary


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
async def test_critic_stops_at_max_retry_without_quality_approval(sample_state):
    state = dict(sample_state)
    state["summaries"] = []
    state["subtopics"] = ["topic 1"]
    state["critique_iterations"] = 3

    result = await critic_node(state)
    assert result["critic_approved"] is False
    assert result["approved_by_quality"] is False
    assert result["terminated_by_max_iter"] is True


@pytest.mark.asyncio
async def test_critic_requires_confidence_threshold(sample_state):
    state = dict(sample_state)
    state["subtopics"] = []
    state["summaries"] = [
        PaperSummary(
            paper_id="a",
            title="Paper A",
            year=2024,
            relevance_score=0.91,
            key_findings=["A"],
            methodology="M",
            limitations=[],
            claims=[],
        )
    ]

    fake_output = CriticOutput(
        contradictions=[],
        low_confidence_topics=[],
        critic_approved=True,
        confidence_score=0.55,
        critique_summary="Coverage exists but confidence is low.",
    )

    with patch("src.agents.critic._call_critic_llm", return_value=fake_output):
        result = await critic_node(state)

    assert result["approved_by_quality"] is False
    assert result["critic_approved"] is False


@pytest.mark.asyncio
async def test_critic_fallback_handles_claim_value_candidates(sample_state):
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
                    text="Accuracy distribution is 47.8%, 43.3%, 6.1%",
                    metric="accuracy",
                    value="47.8%, 43.3%, 6.1%",
                    dataset="PopQA",
                    confidence="high",
                )
            ],
        ),
        PaperSummary(
            paper_id="b",
            title="Paper B",
            year=2024,
            relevance_score=0.9,
            key_findings=["B"],
            methodology="M",
            limitations=[],
            claims=[
                Claim(
                    text="Accuracy distribution is 30.0%, 50.0%, 20.0%",
                    metric="accuracy",
                    value="30.0%, 50.0%, 20.0%",
                    dataset="PopQA",
                    confidence="high",
                )
            ],
        ),
    ]

    with patch("src.agents.critic._call_critic_llm", side_effect=Exception("llm unavailable")):
        result = await critic_node(state)

    assert result["contradictions"]
