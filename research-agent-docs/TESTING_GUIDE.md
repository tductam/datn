# TESTING_GUIDE.md — Hướng dẫn Testing Chi tiết

> Chi tiết test strategy: unit test patterns với mock LLM, integration test, evaluation benchmarks, fixtures, và CI setup. AI coding tools tham khảo file này khi viết tests.

---

## Test Architecture Overview

```
tests/
├── __init__.py
├── conftest.py               # Shared fixtures (mock LLM, sample data)
│
├── test_agents/              # Unit tests — mock LLM, fast
│   ├── __init__.py
│   ├── test_planner.py
│   ├── test_searcher.py
│   ├── test_memory.py
│   ├── test_summarizer.py
│   ├── test_critic.py
│   └── test_writer.py
│
├── test_tools/               # Integration tests — real API, slow
│   ├── __init__.py
│   ├── test_arxiv_tool.py
│   ├── test_semantic_scholar.py
│   ├── test_pdf_loader.py
│   └── test_vector_store.py
│
├── test_graph/               # Graph structure tests
│   ├── __init__.py
│   ├── test_state.py
│   ├── test_conditions.py
│   └── test_workflow.py
│
├── test_models/              # Schema validation tests
│   ├── __init__.py
│   ├── test_schemas.py
│   └── test_llm_factory.py
│
└── evaluation/               # Benchmark suite — expensive
    ├── benchmark_questions.json
    ├── contradiction_benchmark.json
    └── eval_runner.py
```

---

## Test Categories & Commands

```bash
# 1. Unit tests — no API calls, fast (< 30s)
pytest tests/test_agents/ tests/test_models/ tests/test_graph/ -v

# 2. Integration tests — real API calls, needs keys
pytest tests/test_tools/ -v -m integration

# 3. All fast tests
pytest tests/ -v -m "not integration and not evaluation" 

# 4. Full evaluation (expensive, slow)
python tests/evaluation/eval_runner.py --all

# 5. Single component evaluation
python tests/evaluation/eval_runner.py --component searcher

# 6. Coverage report
pytest tests/ -v --cov=src --cov-report=html -m "not integration"
```

**Coverage target:** ≥ 60% cho `src/` directory.

---

## Shared Fixtures — `conftest.py`

```python
# tests/conftest.py
"""
Shared test fixtures for the Research Agent test suite.
"""
import pytest
import json
from unittest.mock import AsyncMock, MagicMock
from datetime import datetime

from src.models.schemas import (
    Paper, PaperSummary, Claim, Contradiction,
    ResearchConfig, Report, PaperSource, DepthLevel
)


# ---------- Sample Data Fixtures ----------

@pytest.fixture
def sample_research_question():
    return "What are the limitations of RAG in multi-hop reasoning?"


@pytest.fixture
def sample_config():
    return ResearchConfig(
        depth=DepthLevel.STANDARD,
        max_papers=15,
        year_from=2022,
    )


@pytest.fixture
def sample_papers():
    return [
        Paper(
            id="arxiv:2310.11511",
            title="Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection",
            authors=["Asai et al."],
            abstract="We introduce Self-RAG, a new framework that...",
            year=2023,
            pdf_url="https://arxiv.org/pdf/2310.11511",
            source=PaperSource.ARXIV,
        ),
        Paper(
            id="arxiv:2305.14314",
            title="Active Retrieval Augmented Generation",
            authors=["Jiang et al."],
            abstract="We propose Forward-Looking Active RAG (FLARE)...",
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
            pdf_url=None,
            source=PaperSource.SEMANTIC_SCHOLAR,
            citation_count=142,
        ),
    ]


@pytest.fixture
def sample_summaries():
    return [
        PaperSummary(
            paper_id="arxiv:2310.11511",
            title="Self-RAG",
            relevance_score=0.87,
            key_findings=[
                "Self-RAG outperforms standard RAG on multi-hop benchmarks",
                "Retrieval is selective, not always triggered",
            ],
            methodology="Fine-tuned LLaMA-2 with reflection tokens",
            limitations=["Requires fine-tuning", "English only"],
            datasets_used=["PopQA", "PubHealth"],
            claims=[
                Claim(
                    text="Achieves 88.3% accuracy on PopQA",
                    metric="accuracy",
                    value=88.3,
                    dataset="PopQA",
                    confidence="high"
                )
            ],
        ),
        PaperSummary(
            paper_id="arxiv:2305.14314",
            title="FLARE",
            relevance_score=0.82,
            key_findings=[
                "FLARE retrieves only when the LLM's confidence is low",
            ],
            methodology="Active retrieval during generation",
            limitations=["Latency overhead from multiple retrieval steps"],
            datasets_used=["2WikiMQA", "HotpotQA"],
            claims=[],
        ),
    ]


@pytest.fixture
def sample_contradictions():
    return [
        Contradiction(
            paper_a_id="arxiv:2310.11511",
            paper_b_id="s2:IRCoT",
            claim_a=Claim(text="Self-RAG: 88.3% on PopQA", metric="accuracy", value=88.3, dataset="PopQA", confidence="high"),
            claim_b=Claim(text="IRCoT: 92.1% on PopQA", metric="accuracy", value=92.1, dataset="PopQA", confidence="high"),
            severity="low",
            explanation="Different approaches, slightly different results on same benchmark"
        )
    ]


@pytest.fixture
def sample_state(sample_research_question, sample_config, sample_papers, sample_summaries):
    """Complete ResearchState for testing."""
    return {
        "research_question": sample_research_question,
        "config": sample_config,
        "subtopics": ["RAG fundamentals", "Multi-hop challenges", "RAG benchmarks"],
        "search_queries": ["RAG multi-hop reasoning 2023"],
        "raw_papers": sample_papers,
        "search_iterations": 1,
        "already_processed": [],
        "new_papers": sample_papers,
        "summaries": sample_summaries,
        "contradictions": [],
        "low_confidence_topics": [],
        "critic_approved": False,
        "critique_iterations": 0,
        "final_report": None,
        "messages": [],
        "error": None,
    }


# ---------- Mock LLM Fixtures ----------

@pytest.fixture
def mock_llm():
    """Mock LLM that returns configurable responses."""
    llm = AsyncMock()
    return llm


def make_llm_response(content: dict | str) -> MagicMock:
    """Helper to create a mock LLM response."""
    response = MagicMock()
    if isinstance(content, dict):
        response.content = json.dumps(content)
    else:
        response.content = content
    return response


@pytest.fixture
def mock_planner_response():
    return make_llm_response({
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
        "reasoning": "Test reasoning"
    })


@pytest.fixture
def mock_critic_approved_response():
    return make_llm_response({
        "contradictions": [],
        "low_confidence_topics": [],
        "critic_approved": True,
        "confidence_score": 0.85,
        "critique_summary": "All topics adequately covered"
    })


@pytest.fixture
def mock_critic_retry_response():
    return make_llm_response({
        "contradictions": [],
        "low_confidence_topics": ["Multi-hop reasoning solutions"],
        "critic_approved": False,
        "confidence_score": 0.55,
        "critique_summary": "Topic 'solutions' needs more evidence"
    })


# ---------- Pytest Markers ----------

def pytest_configure(config):
    config.addinivalue_line("markers", "integration: marks tests that call real APIs")
    config.addinivalue_line("markers", "evaluation: marks expensive evaluation tests")
    config.addinivalue_line("markers", "slow: marks slow tests")
```

---

## Unit Test Patterns

### Pattern 1: Testing an Agent Node (Mock LLM)

```python
# tests/test_agents/test_planner.py
import pytest
from unittest.mock import patch, AsyncMock

from src.agents.planner import planner_node


@pytest.mark.asyncio
async def test_planner_generates_subtopics(sample_state, mock_llm, mock_planner_response):
    """Planner should generate subtopics and search queries from a research question."""
    mock_llm.ainvoke.return_value = mock_planner_response

    with patch("src.agents.planner.get_llm", return_value=mock_llm):
        result = await planner_node(sample_state)

    assert "subtopics" in result
    assert len(result["subtopics"]) >= 3
    assert "search_queries" in result
    assert len(result["search_queries"]) >= 2


@pytest.mark.asyncio
async def test_planner_handles_json_error(sample_state, mock_llm):
    """Planner should handle JSON parse errors gracefully."""
    response = AsyncMock()
    response.content = "This is not JSON"
    mock_llm.ainvoke.return_value = response

    with patch("src.agents.planner.get_llm", return_value=mock_llm):
        result = await planner_node(sample_state)

    # Should return safe defaults instead of crashing
    assert result.get("error") is not None or result.get("subtopics") is not None
```

### Pattern 2: Testing Critic Routing Conditions

```python
# tests/test_graph/test_conditions.py
import pytest
from src.graph.conditions import critic_routing


def test_critic_approves_when_all_topics_covered():
    state = {
        "critique_iterations": 1,
        "low_confidence_topics": [],
        "critic_approved": True,
    }
    assert critic_routing(state) == "approved"


def test_critic_retries_when_topics_missing():
    state = {
        "critique_iterations": 1,
        "low_confidence_topics": ["Multi-hop solutions"],
        "critic_approved": False,
    }
    assert critic_routing(state) == "retry_search"


def test_critic_stops_at_max_retries():
    state = {
        "critique_iterations": 3,
        "low_confidence_topics": ["Still missing"],
        "critic_approved": False,
    }
    assert critic_routing(state) == "max_retry"


def test_critic_defaults_to_retry():
    state = {
        "critique_iterations": 0,
        "low_confidence_topics": [],
        "critic_approved": False,
    }
    assert critic_routing(state) == "retry_search"
```

### Pattern 3: Testing Pydantic Schema Validation

```python
# tests/test_models/test_schemas.py
import pytest
from pydantic import ValidationError

from src.models.schemas import Paper, PaperSummary, PaperSource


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
    """relevance_score must be between 0.0 and 1.0"""
    with pytest.raises(ValidationError):
        PaperSummary(
            paper_id="test",
            title="Test",
            relevance_score=1.5,  # Out of bounds
            key_findings=["Finding 1"],
            methodology="Test",
            limitations=["Limit 1"],
        )


def test_paper_summary_serialization(sample_summaries):
    """Summaries should serialize and deserialize correctly."""
    summary = sample_summaries[0]
    json_str = summary.model_dump_json()
    restored = PaperSummary.model_validate_json(json_str)
    assert restored.paper_id == summary.paper_id
    assert restored.relevance_score == summary.relevance_score
```

### Pattern 4: Testing Memory Agent (Mock Chroma)

```python
# tests/test_agents/test_memory.py
import pytest
from unittest.mock import patch, MagicMock

from src.agents.memory import memory_check_node


@pytest.mark.asyncio
async def test_memory_separates_new_and_cached(sample_state, sample_summaries):
    """Memory agent should identify which papers are new vs cached."""
    # Mock Chroma: first paper already exists
    with patch("src.agents.memory.get_existing_ids", return_value=["arxiv:2310.11511"]):
        with patch("src.agents.memory.get_summary", return_value=sample_summaries[0]):
            result = await memory_check_node(sample_state)

    assert len(result["new_papers"]) == 2  # 2 out of 3 are new
    assert "arxiv:2310.11511" in result["already_processed"]
    assert len(result["summaries"]) == 1  # 1 cached summary


@pytest.mark.asyncio
async def test_memory_handles_chroma_failure(sample_state):
    """When Chroma fails, treat all papers as new."""
    with patch("src.agents.memory.get_existing_ids", side_effect=Exception("Chroma down")):
        result = await memory_check_node(sample_state)

    # All papers treated as new
    assert len(result["new_papers"]) == len(sample_state["raw_papers"])
    assert result["already_processed"] == []
```

---

## Integration Test Patterns

```python
# tests/test_tools/test_arxiv_tool.py
import pytest

from src.tools.arxiv_tool import search_arxiv


@pytest.mark.integration
@pytest.mark.asyncio
async def test_arxiv_search_returns_papers():
    """ArXiv search should return relevant papers."""
    papers = await search_arxiv(
        query="retrieval augmented generation",
        max_results=3,
        year_from=2023
    )
    assert len(papers) > 0
    assert all(p.source.value == "arxiv" for p in papers)
    assert all(p.year >= 2023 for p in papers)


@pytest.mark.integration
@pytest.mark.asyncio
async def test_arxiv_handles_empty_results():
    """ArXiv should return empty list for nonsense query."""
    papers = await search_arxiv(
        query="xyzzy123nonsensequery",
        max_results=5,
    )
    assert isinstance(papers, list)
```

---

## Evaluation Test Pattern

Xem chi tiết trong [EVALUATION.md](./EVALUATION.md).

```python
# tests/evaluation/eval_runner.py — usage
# pytest không chạy file này — chạy trực tiếp bằng python

# Chạy evaluation cho một component:
# python tests/evaluation/eval_runner.py --component searcher

# Output: evaluation_results.json + console summary
```

### Benchmark Data Format

```json
// tests/evaluation/benchmark_questions.json
[
    {
        "question": "What are the main approaches to reduce hallucination in LLMs?",
        "reference_findings": [
            "RLHF significantly reduces hallucination",
            "RAG grounds responses in retrieved facts",
            "Self-consistency via multiple sampling helps"
        ],
        "reference_paper_ids": [
            "arxiv:2203.02155",
            "arxiv:2005.11401"
        ]
    }
]
```

---

## pytest Configuration

```ini
# pytest.ini hoặc trong pyproject.toml
[tool.pytest.ini_options]
testpaths = ["tests"]
asyncio_mode = "auto"
markers = [
    "integration: marks tests that call real APIs (deselect with '-m not integration')",
    "evaluation: marks expensive evaluation tests",
    "slow: marks slow-running tests",
]
filterwarnings = [
    "ignore::DeprecationWarning",
]
```

---

## Coverage Configuration

```ini
# .coveragerc
[run]
source = src
omit =
    src/ui/*
    tests/*
    */__init__.py

[report]
fail_under = 60
show_missing = true
exclude_lines =
    pragma: no cover
    def __repr__
    if __name__ == .__main__
    raise NotImplementedError
```

---

## Test Execution Checklist

| Phase | Command | Expected |
|-------|---------|----------|
| After Phase 1 (Foundation) | `pytest tests/test_models/ -v` | All pass |
| After Phase 2 (Tools) | `pytest tests/test_tools/ -v -m "not integration"` | All pass |
| After Phase 3 (Graph) | `pytest tests/test_graph/ -v` | All pass |
| After Phase 4 (Agents) | `pytest tests/test_agents/ -v` | All pass |
| After Phase 5 (Workflow) | `pytest tests/ -v -m "not integration"` | All pass, ≥60% coverage |
| Sprint 5 (Evaluation) | `python tests/evaluation/eval_runner.py --all` | Results meet targets |
