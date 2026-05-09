"""Shared fixtures for tests."""

from __future__ import annotations

import json
from unittest.mock import AsyncMock, MagicMock

import pytest

from src.models.schemas import (
    Claim,
    Contradiction,
    DepthLevel,
    Paper,
    PaperSource,
    PaperSummary,
    ResearchConfig,
)


@pytest.fixture
def sample_research_question() -> str:
    return "What are the limitations of RAG in multi-hop reasoning?"


@pytest.fixture
def sample_config() -> ResearchConfig:
    return ResearchConfig(depth=DepthLevel.STANDARD, max_papers=15, year_from=2022)


@pytest.fixture
def sample_papers() -> list[Paper]:
    return [
        Paper(
            id="arxiv:2310.11511",
            title="Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection",
            authors=["Asai et al."],
            abstract="We introduce Self-RAG, a new framework...",
            year=2023,
            pdf_url="https://arxiv.org/pdf/2310.11511",
            source=PaperSource.ARXIV,
        ),
        Paper(
            id="arxiv:2305.14314",
            title="Active Retrieval Augmented Generation",
            authors=["Jiang et al."],
            abstract="We propose Forward-Looking Active RAG...",
            year=2023,
            pdf_url="https://arxiv.org/pdf/2305.14314",
            source=PaperSource.ARXIV,
        ),
        Paper(
            id="s2:IRCoT",
            title="Interleaving Retrieval with Chain-of-Thought Reasoning",
            authors=["Trivedi et al."],
            abstract="We present IRCoT, which interleaves retrieval...",
            year=2023,
            source=PaperSource.SEMANTIC_SCHOLAR,
            citation_count=142,
        ),
    ]


@pytest.fixture
def sample_summaries() -> list[PaperSummary]:
    return [
        PaperSummary(
            paper_id="arxiv:2310.11511",
            title="Self-RAG",
            relevance_score=0.87,
            key_findings=["Self-RAG outperforms standard RAG on multi-hop benchmarks"],
            methodology="Fine-tuned LLaMA-2 with reflection tokens",
            limitations=["Requires fine-tuning", "English only"],
            datasets_used=["PopQA", "PubHealth"],
            claims=[
                Claim(
                    text="Achieves 88.3% accuracy on PopQA",
                    metric="accuracy",
                    value=88.3,
                    dataset="PopQA",
                    confidence="high",
                )
            ],
        )
    ]


@pytest.fixture
def sample_contradictions() -> list[Contradiction]:
    return [
        Contradiction(
            paper_a_id="arxiv:2310.11511",
            paper_b_id="s2:IRCoT",
            claim_a=Claim(
                text="Self-RAG: 88.3% on PopQA",
                metric="accuracy",
                value=88.3,
                dataset="PopQA",
                confidence="high",
            ),
            claim_b=Claim(
                text="IRCoT: 92.1% on PopQA",
                metric="accuracy",
                value=92.1,
                dataset="PopQA",
                confidence="high",
            ),
            severity="low",
            explanation="Small difference on same benchmark.",
        )
    ]


@pytest.fixture
def sample_state(sample_research_question, sample_config, sample_papers, sample_summaries):
    return {
        "research_question": sample_research_question,
        "config": sample_config,
        "subtopics": ["RAG fundamentals", "Multi-hop challenges", "RAG benchmarks"],
        "search_queries": ["RAG multi-hop reasoning 2023"],
        "question_year_from": 2022,
        "question_year_to": None,
        "question_year_explicit": False,
        "question_year_strict": False,
        "question_year_source": "config_default",
        "raw_papers": sample_papers,
        "search_iterations": 1,
        "already_processed": [],
        "new_papers": sample_papers,
        "summaries": sample_summaries,
        "contradictions": [],
        "low_confidence_topics": [],
        "critic_approved": False,
        "approved_by_quality": False,
        "terminated_by_max_iter": False,
        "critique_iterations": 0,
        "confidence_score": 0.0,
        "critique_summary": "",
        "final_report": None,
        "run_metrics": {},
        "error_details": [],
        "messages": [],
        "error": None,
    }


@pytest.fixture
def mock_llm() -> AsyncMock:
    return AsyncMock()


def make_llm_response(content: dict | str) -> MagicMock:
    response = MagicMock()
    response.content = json.dumps(content) if isinstance(content, dict) else content
    return response


@pytest.fixture
def mock_planner_response() -> MagicMock:
    return make_llm_response(
        {
            "subtopics": [
                "RAG architecture fundamentals",
                "Multi-hop reasoning challenges",
                "Current RAG benchmarks",
            ],
            "search_queries": [
                "RAG multi-hop reasoning limitations 2023",
                "retrieval augmented generation chain reasoning",
            ],
            "estimated_papers_needed": 15,
            "reasoning": "Test reasoning",
        }
    )


def pytest_configure(config):
    config.addinivalue_line("markers", "integration: marks tests that call real APIs")
    config.addinivalue_line("markers", "evaluation: marks expensive evaluation tests")
    config.addinivalue_line("markers", "slow: marks slow tests")
