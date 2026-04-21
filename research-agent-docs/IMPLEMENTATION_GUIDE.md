# IMPLEMENTATION_GUIDE.md — Hướng dẫn Implement từng Module

> Hướng dẫn chi tiết implement từng file theo **thứ tự dependency**. Bắt đầu từ foundation (config, schemas) → tools → agents → graph → UI. Mỗi file có skeleton code, edge cases, và acceptance criteria.

---

## Thứ tự implement (Dependency Order)

```
Phase 1: Foundation
  config.py → schemas.py → llm_factory.py → prompts.py

Phase 2: Tools
  arxiv_tool.py → semantic_scholar.py → pdf_loader.py → vector_store.py

Phase 3: Graph Foundation  
  state.py → conditions.py

Phase 4: Agents (song song được)
  planner.py → searcher.py → memory.py → summarizer.py → critic.py → writer.py

Phase 5: Graph Assembly
  workflow.py

Phase 6: UI
  app.py
```

---

## Phase 1: Foundation

### 1.1 `src/config.py`

**Mục đích:** Centralized configuration — tất cả env vars đọc từ đây. KHÔNG import `os.environ` ở bất kỳ file nào khác.

**Dependencies:** Không có (file đầu tiên implement)

```python
"""
Centralized configuration for the Research Agent system.
All environment variables are read here. Other modules import from this file.
"""
import os
from dotenv import load_dotenv

load_dotenv()

# --- LLM ---
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "")
ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY", "")
LLM_PROVIDER = os.environ.get("LLM_PROVIDER", "openai")    # openai | anthropic | ollama
LLM_MODEL = os.environ.get("LLM_MODEL", "gpt-4o")
LLM_TEMPERATURE = float(os.environ.get("LLM_TEMPERATURE", "0"))

# --- Storage ---
CHROMA_PATH = os.environ.get("CHROMA_PATH", "./data/chroma")
SQLITE_PATH = os.environ.get("SQLITE_PATH", "./data/metadata.db")
CHROMA_COLLECTION_NAME = os.environ.get("CHROMA_COLLECTION_NAME", "research_papers")

# --- Agent Config ---
MAX_CRITIQUE_ITERATIONS = int(os.environ.get("MAX_CRITIQUE_ITERATIONS", "3"))
MAX_PAPERS_PER_SEARCH = int(os.environ.get("MAX_PAPERS_PER_SEARCH", "10"))
MIN_RELEVANCE_THRESHOLD = float(os.environ.get("MIN_RELEVANCE_THRESHOLD", "0.6"))
ARXIV_RATE_LIMIT_SECONDS = float(os.environ.get("ARXIV_RATE_LIMIT_SECONDS", "3.0"))

# --- Academic APIs ---
SEMANTIC_SCHOLAR_API_KEY = os.environ.get("SEMANTIC_SCHOLAR_API_KEY", "")
SEMANTIC_SCHOLAR_BASE_URL = "https://api.semanticscholar.org/graph/v1"

# --- UI ---
STREAMLIT_PORT = int(os.environ.get("STREAMLIT_PORT", "8501"))

# --- Logging ---
LOG_LEVEL = os.environ.get("LOG_LEVEL", "INFO")
```

**Acceptance criteria:**
- [ ] Import `from src.config import OPENAI_API_KEY` hoạt động
- [ ] Defaults hợp lý cho mọi optional vars
- [ ] Không crash nếu `.env` không tồn tại

---

### 1.2 `src/models/schemas.py`

**Mục đích:** Tất cả Pydantic data models. KHÔNG có business logic.

**Dependencies:** `pydantic`

```python
"""
Pydantic data models for the Research Agent system.
These are pure data containers — NO business logic here.
"""
from pydantic import BaseModel, Field
from typing import List, Optional
from datetime import datetime
from enum import Enum


class DepthLevel(str, Enum):
    QUICK = "quick"
    STANDARD = "standard"
    COMPREHENSIVE = "comprehensive"


class PaperSource(str, Enum):
    ARXIV = "arxiv"
    SEMANTIC_SCHOLAR = "semantic_scholar"
    WEB = "web"


class Paper(BaseModel):
    """Raw paper metadata from search APIs."""
    id: str                                    # "arxiv:2310.11511" hoặc "s2:abc123"
    title: str
    authors: List[str]
    abstract: str
    year: int
    pdf_url: Optional[str] = None
    source: PaperSource
    citation_count: Optional[int] = None


class Claim(BaseModel):
    """A specific verifiable claim from a paper."""
    text: str
    metric: Optional[str] = None               # "accuracy", "F1", "BLEU"
    value: Optional[float] = None              # numerical value
    dataset: Optional[str] = None              # dataset name
    confidence: str = "medium"                 # "high" | "medium" | "low"


class PaperSummary(BaseModel):
    """Structured summary of a paper, output of Summarizer agent."""
    paper_id: str
    title: str
    relevance_score: float = Field(ge=0.0, le=1.0)
    key_findings: List[str]
    methodology: str
    limitations: List[str]
    datasets_used: List[str] = []
    claims: List[Claim] = []
    processed_at: datetime = Field(default_factory=datetime.now)


class Contradiction(BaseModel):
    """A contradiction between two papers' claims."""
    paper_a_id: str
    paper_b_id: str
    claim_a: Claim
    claim_b: Claim
    severity: str                              # "high" | "medium" | "low"
    explanation: str


class ResearchConfig(BaseModel):
    """User-provided research configuration."""
    depth: DepthLevel = DepthLevel.STANDARD
    max_papers: int = Field(default=15, ge=5, le=50)
    year_from: int = Field(default=2020, ge=2000, le=2030)
    preferred_sources: List[PaperSource] = [PaperSource.ARXIV, PaperSource.SEMANTIC_SCHOLAR]
    language: str = "en"


class Report(BaseModel):
    """Final research synthesis report."""
    research_question: str
    executive_summary: str
    key_findings: List[str]
    contradictions: List[Contradiction] = []
    research_gaps: List[str] = []
    papers_analyzed: int
    confidence_score: float = Field(ge=0.0, le=1.0)
    generated_at: datetime = Field(default_factory=datetime.now)
    raw_markdown: str                          # full report as markdown
```

**Edge cases:**
- `relevance_score` must be between 0.0 and 1.0 — enforced by `Field(ge=0.0, le=1.0)`
- `max_papers` min 5, max 50 — validated by Pydantic
- `processed_at` auto-set to now — no need to pass explicitly

**Acceptance criteria:**
- [ ] `Paper(id="arxiv:123", ...)` tạo object thành công
- [ ] `PaperSummary(relevance_score=1.5, ...)` raise ValidationError
- [ ] `model.model_dump_json()` serialize/deserialize chính xác

---

### 1.3 `src/models/llm_factory.py`

**Mục đích:** Factory function tạo LLM instances. Pluggable giữa providers.

**Dependencies:** `src/config`, `langchain-openai`, `langchain-anthropic`

```python
"""
LLM factory — creates the appropriate LLM instance based on config.
"""
import logging
from src.config import LLM_PROVIDER, LLM_MODEL, LLM_TEMPERATURE, OPENAI_API_KEY, ANTHROPIC_API_KEY

logger = logging.getLogger(__name__)


def get_llm(
    provider: str = None,
    model: str = None,
    temperature: float = None,
    json_mode: bool = True
):
    """
    Create an LLM instance.
    
    Args:
        provider: "openai" | "anthropic" | "ollama". Defaults to config.
        model: Model name. Defaults to config.
        temperature: 0 for structured output. Defaults to config.
        json_mode: If True, enforce JSON output (OpenAI only).
    
    Returns:
        LangChain chat model instance.
    """
    provider = provider or LLM_PROVIDER
    model = model or LLM_MODEL
    temperature = temperature if temperature is not None else LLM_TEMPERATURE

    logger.info(f"Creating LLM: provider={provider}, model={model}, temp={temperature}")

    if provider == "openai":
        from langchain_openai import ChatOpenAI
        kwargs = {
            "model": model,
            "temperature": temperature,
            "api_key": OPENAI_API_KEY,
        }
        if json_mode:
            kwargs["model_kwargs"] = {"response_format": {"type": "json_object"}}
        return ChatOpenAI(**kwargs)

    elif provider == "anthropic":
        from langchain_anthropic import ChatAnthropic
        return ChatAnthropic(
            model=model or "claude-3-5-sonnet-20241022",
            temperature=temperature,
            max_tokens=4096,
            api_key=ANTHROPIC_API_KEY,
        )

    elif provider == "ollama":
        from langchain_ollama import ChatOllama
        return ChatOllama(
            model=model or "llama3.2",
            temperature=temperature,
        )

    else:
        raise ValueError(f"Unknown LLM provider: {provider}")
```

**Edge cases:**
- Anthropic không hỗ trợ `response_format` JSON mode — cần parse response thủ công
- Ollama cần server đang chạy — check connection trước khi gọi
- Lazy imports để tránh import error khi chỉ dùng 1 provider

---

### 1.4 `src/models/prompts.py`

**Mục đích:** Tất cả prompt templates. Copy từ [PROMPTS_CATALOG.md](./PROMPTS_CATALOG.md).

**Dependencies:** Không có

```python
"""
Centralized prompt templates for all agents.
See PROMPTS_CATALOG.md for detailed documentation of each prompt.
"""

PLANNER_PROMPT = """..."""        # Copy from PROMPTS_CATALOG.md Section 1
SEARCHER_RETRY_PROMPT = """...""" # Copy from PROMPTS_CATALOG.md Section 2
SUMMARIZER_PROMPT = """..."""     # Copy from PROMPTS_CATALOG.md Section 3
CRITIC_PROMPT = """..."""         # Copy from PROMPTS_CATALOG.md Section 4
WRITER_PROMPT = """..."""         # Copy from PROMPTS_CATALOG.md Section 5

# Evaluation prompts
FAITHFULNESS_JUDGE_PROMPT = """..."""
COMPLETENESS_JUDGE_PROMPT = """..."""
REPORT_QUALITY_JUDGE_PROMPT = """..."""
```

---

## Phase 2: Tools

### 2.1 `src/tools/arxiv_tool.py`

**Mục đích:** Search ArXiv API, return list of Paper objects.

**Dependencies:** `arxiv`, `src/models/schemas.Paper`, `src/config`

```python
"""
ArXiv search tool — wraps the arxiv Python SDK.
"""
import asyncio
import logging
from typing import List

import arxiv

from src.config import MAX_PAPERS_PER_SEARCH, ARXIV_RATE_LIMIT_SECONDS
from src.models.schemas import Paper, PaperSource

logger = logging.getLogger(__name__)


async def search_arxiv(
    query: str,
    max_results: int = None,
    year_from: int = 2020
) -> List[Paper]:
    """
    Search ArXiv for papers matching query.
    
    Args:
        query: Search query string
        max_results: Max papers to return (default from config)
        year_from: Only include papers from this year onwards
    
    Returns:
        List of Paper objects, deduplicated by ID
    """
    max_results = max_results or MAX_PAPERS_PER_SEARCH
    logger.info(f"ArXiv search: '{query}', max={max_results}, from={year_from}")

    # Rate limiting
    await asyncio.sleep(ARXIV_RATE_LIMIT_SECONDS)

    try:
        client = arxiv.Client()
        search = arxiv.Search(
            query=query,
            max_results=max_results * 2,  # fetch extra, filter by year
            sort_by=arxiv.SortCriterion.Relevance
        )

        papers = []
        for result in client.results(search):
            if result.published.year >= year_from:
                papers.append(Paper(
                    id=f"arxiv:{result.entry_id.split('/')[-1]}",
                    title=result.title,
                    authors=[a.name for a in result.authors[:5]],  # limit authors
                    abstract=result.summary,
                    year=result.published.year,
                    pdf_url=result.pdf_url,
                    source=PaperSource.ARXIV,
                ))

            if len(papers) >= max_results:
                break

        logger.info(f"ArXiv returned {len(papers)} papers for '{query}'")
        return papers

    except Exception as e:
        logger.error(f"ArXiv search failed for '{query}': {e}")
        return []  # graceful degradation
```

**Edge cases:**
- ArXiv rate limit: 1 request / 3 seconds — enforced by `asyncio.sleep()`
- API timeout → return empty list, not crash
- Paper mới chưa có official arxiv ID → handle entry_id parsing safely
- Authors list có thể rất dài → limit to 5

---

### 2.2 `src/tools/semantic_scholar.py`

**Mục đích:** Search Semantic Scholar for papers with citation metrics.

**Dependencies:** `requests`, `src/config`, `src/models/schemas`

```python
"""
Semantic Scholar API tool — search papers with citation metrics.
"""
import logging
from typing import List, Optional

import requests

from src.config import SEMANTIC_SCHOLAR_API_KEY, SEMANTIC_SCHOLAR_BASE_URL
from src.models.schemas import Paper, PaperSource

logger = logging.getLogger(__name__)

DEFAULT_FIELDS = [
    "title", "authors", "year", "abstract",
    "citationCount", "influentialCitationCount",
    "openAccessPdf", "externalIds"
]


async def search_papers(
    query: str,
    limit: int = 10,
    fields: List[str] = None
) -> List[Paper]:
    """Search Semantic Scholar for papers."""
    fields = fields or DEFAULT_FIELDS
    logger.info(f"S2 search: '{query}', limit={limit}")

    try:
        headers = {}
        if SEMANTIC_SCHOLAR_API_KEY:
            headers["x-api-key"] = SEMANTIC_SCHOLAR_API_KEY

        resp = requests.get(
            f"{SEMANTIC_SCHOLAR_BASE_URL}/paper/search",
            params={
                "query": query,
                "limit": limit,
                "fields": ",".join(fields)
            },
            headers=headers,
            timeout=30
        )
        resp.raise_for_status()
        data = resp.json().get("data", [])

        papers = []
        for item in data:
            if not item.get("abstract"):
                continue  # skip papers without abstract

            # Extract PDF URL if available
            pdf_url = None
            if item.get("openAccessPdf"):
                pdf_url = item["openAccessPdf"].get("url")

            # Build paper ID
            external_ids = item.get("externalIds", {})
            paper_id = external_ids.get("ArXiv", external_ids.get("DOI", item.get("paperId", "")))

            papers.append(Paper(
                id=f"s2:{paper_id}",
                title=item.get("title", ""),
                authors=[a.get("name", "") for a in item.get("authors", [])[:5]],
                abstract=item.get("abstract", ""),
                year=item.get("year", 0),
                pdf_url=pdf_url,
                source=PaperSource.SEMANTIC_SCHOLAR,
                citation_count=item.get("citationCount"),
            ))

        logger.info(f"S2 returned {len(papers)} papers for '{query}'")
        return papers

    except requests.RequestException as e:
        logger.error(f"S2 search failed for '{query}': {e}")
        return []

    except Exception as e:
        logger.error(f"S2 unexpected error for '{query}': {e}")
        return []
```

**Edge cases:**
- Rate limit: 100 req/5 min without key, 1 req/s with key
- Abstract can be null → skip those papers
- OpenAccessPdf can be null → pdf_url = None
- ExternalIds format varies → try multiple ID types

---

### 2.3 `src/tools/pdf_loader.py`

**Mục đích:** Download PDF và extract text.

```python
"""
PDF text extraction tool.
Downloads and extracts text from paper PDFs.
"""
import logging
from typing import Optional

import requests
from pypdf import PdfReader
from io import BytesIO

logger = logging.getLogger(__name__)


async def load_pdf(url: str, max_pages: int = 20) -> str:
    """
    Download PDF and extract text.
    
    Args:
        url: PDF URL (typically from ArXiv)
        max_pages: Maximum pages to extract
    
    Returns:
        Extracted text, or empty string on failure
    """
    if not url:
        return ""

    logger.info(f"Loading PDF: {url}")

    try:
        resp = requests.get(url, timeout=60)
        resp.raise_for_status()

        reader = PdfReader(BytesIO(resp.content))
        pages = reader.pages[:max_pages]

        text = ""
        for page in pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"

        logger.info(f"PDF extracted: {len(text)} chars from {len(pages)} pages")
        return text.strip()

    except requests.RequestException as e:
        logger.warning(f"PDF download failed for {url}: {e}")
        return ""

    except Exception as e:
        logger.warning(f"PDF parse failed for {url}: {e}")
        return ""


def needs_full_text(paper_length_estimate: int = 0) -> bool:
    """Determine if we should load full PDF or just use abstract."""
    # Papers under ~8 pages — load full text
    # Otherwise use abstract + intro + conclusion strategy
    return paper_length_estimate <= 8
```

---

### 2.4 `src/tools/vector_store.py`

**Mục đích:** ChromaDB wrapper — embed, store, query, check existing.

```python
"""
ChromaDB vector store operations.
Manages paper embeddings and cached summaries.
"""
import logging
from typing import List, Optional

import chromadb
from chromadb.utils import embedding_functions

from src.config import CHROMA_PATH, CHROMA_COLLECTION_NAME, OPENAI_API_KEY
from src.models.schemas import PaperSummary

logger = logging.getLogger(__name__)

# Module-level initialization (singleton pattern)
_client: Optional[chromadb.ClientAPI] = None
_collection = None


def get_collection():
    """Get or create the Chroma collection (lazy initialization)."""
    global _client, _collection

    if _collection is None:
        _client = chromadb.PersistentClient(path=CHROMA_PATH)
        embed_fn = embedding_functions.OpenAIEmbeddingFunction(
            api_key=OPENAI_API_KEY,
            model_name="text-embedding-3-small"
        )
        _collection = _client.get_or_create_collection(
            name=CHROMA_COLLECTION_NAME,
            embedding_function=embed_fn,
            metadata={"hnsw:space": "cosine"}
        )
        logger.info(f"Chroma collection '{CHROMA_COLLECTION_NAME}' ready, {_collection.count()} docs")

    return _collection


def embed_and_store(paper_id: str, summary: PaperSummary) -> None:
    """Store a paper summary in Chroma."""
    collection = get_collection()
    collection.add(
        documents=[summary.model_dump_json()],
        ids=[paper_id],
        metadatas=[{
            "title": summary.title,
            "year": str(summary.processed_at.year),
            "relevance": str(summary.relevance_score),
        }]
    )
    logger.info(f"Stored summary for {paper_id}")


def get_existing_ids(paper_ids: List[str]) -> List[str]:
    """Check which paper IDs already exist in Chroma."""
    if not paper_ids:
        return []
    collection = get_collection()
    try:
        results = collection.get(ids=paper_ids, include=[])
        return results["ids"]
    except Exception:
        return []  # IDs not found


def get_summary(paper_id: str) -> Optional[PaperSummary]:
    """Retrieve a cached summary from Chroma."""
    collection = get_collection()
    try:
        results = collection.get(ids=[paper_id], include=["documents"])
        if results["documents"]:
            return PaperSummary.model_validate_json(results["documents"][0])
    except Exception as e:
        logger.warning(f"Failed to retrieve summary for {paper_id}: {e}")
    return None


def similarity_search(query: str, n_results: int = 5) -> List[PaperSummary]:
    """Find similar papers by semantic search."""
    collection = get_collection()
    results = collection.query(
        query_texts=[query],
        n_results=n_results,
        include=["documents"]
    )
    summaries = []
    for doc in results["documents"][0]:
        try:
            summaries.append(PaperSummary.model_validate_json(doc))
        except Exception:
            continue
    return summaries
```

---

## Phase 3: Graph Foundation

### 3.1 `src/graph/state.py`

**Mục đích:** Define `ResearchState` TypedDict — shared state cho toàn bộ pipeline.

**Chi tiết đã có trong:** [DATA_FLOW.md](./DATA_FLOW.md) và [ARCHITECTURE.md](./ARCHITECTURE.md)

```python
"""
LangGraph state definition.
ResearchState is the shared state passed between all agent nodes.
"""
from typing import TypedDict, Annotated, List, Optional
from langgraph.graph.message import add_messages

from src.models.schemas import (
    Paper, PaperSummary, Contradiction, ResearchConfig, Report
)


class ResearchState(TypedDict):
    """Shared state for the research synthesis pipeline."""

    # --- Input (set once at start) ---
    research_question: str
    config: ResearchConfig

    # --- Planner output ---
    subtopics: List[str]
    search_queries: List[str]

    # --- Searcher output ---
    raw_papers: List[Paper]
    search_iterations: int

    # --- Memory output ---
    already_processed: List[str]        # paper IDs already in DB
    new_papers: List[Paper]             # papers needing processing

    # --- Summarizer output ---
    summaries: List[PaperSummary]       # all summaries (cached + new)

    # --- Critic output ---
    contradictions: List[Contradiction]
    low_confidence_topics: List[str]
    critic_approved: bool
    critique_iterations: int

    # --- Writer output ---
    final_report: Optional[Report]

    # --- Metadata ---
    messages: Annotated[list, add_messages]
    error: Optional[str]
```

### 3.2 `src/graph/conditions.py`

```python
"""
Conditional edge functions for LangGraph routing.
"""
from src.graph.state import ResearchState
from src.config import MAX_CRITIQUE_ITERATIONS


def critic_routing(state: ResearchState) -> str:
    """
    Decide where to go after Critic agent.
    
    Returns:
        "retry_search" — need more evidence
        "approved"     — evidence sufficient, proceed to Writer
        "max_retry"    — hit retry limit, proceed to Writer anyway
    """
    if state.get("critique_iterations", 0) >= MAX_CRITIQUE_ITERATIONS:
        return "max_retry"

    if state.get("low_confidence_topics"):
        return "retry_search"

    if state.get("critic_approved", False):
        return "approved"

    return "retry_search"
```

---

## Phase 4: Agents

Mỗi agent follow cùng pattern. Xem [CLAUDE.md](./CLAUDE.md) Agent Node Pattern.

**Implement theo thứ tự:** planner → searcher → memory → summarizer → critic → writer

Chi tiết system prompt, tools, I/O cho mỗi agent → xem [AGENTS.md](./AGENTS.md)

Chi tiết prompt templates → xem [PROMPTS_CATALOG.md](./PROMPTS_CATALOG.md)

### Key Implementation Notes per Agent

| Agent | Key Challenge | Tip |
|-------|--------------|-----|
| Planner | JSON parsing từ LLM | Dùng retry wrapper, validate subtopics >= 3 |
| Searcher | Rate limting + dedup | `asyncio.sleep()` giữa calls, dedup by paper.id |
| Memory | Chroma batch query | Gọi `get_existing_ids()` 1 lần, không loop từng paper |
| Summarizer | PDF loading failures | Fallback về abstract nếu PDF fail |
| Critic | Prompt phải precise | Xem PROMPTS_CATALOG.md tuning notes |
| Writer | Output là raw markdown | KHÔNG parse JSON, nhận raw string từ LLM |

---

## Phase 5: Graph Assembly

### 5.1 `src/graph/workflow.py`

```python
"""
LangGraph workflow assembly — connects all agents into a graph.
NO business logic here — only graph structure.
"""
from langgraph.graph import StateGraph, END

from src.graph.state import ResearchState
from src.graph.conditions import critic_routing
from src.agents.planner import planner_node
from src.agents.searcher import searcher_node
from src.agents.memory import memory_check_node
from src.agents.summarizer import summarizer_node
from src.agents.critic import critic_node
from src.agents.writer import writer_node


def build_graph():
    """Build and compile the research synthesis graph."""
    graph = StateGraph(ResearchState)

    # Add nodes
    graph.add_node("planner", planner_node)
    graph.add_node("searcher", searcher_node)
    graph.add_node("memory", memory_check_node)
    graph.add_node("summarizer", summarizer_node)
    graph.add_node("critic", critic_node)
    graph.add_node("writer", writer_node)

    # Linear edges
    graph.set_entry_point("planner")
    graph.add_edge("planner", "searcher")
    graph.add_edge("searcher", "memory")
    graph.add_edge("memory", "summarizer")
    graph.add_edge("summarizer", "critic")

    # Conditional edge — Critic decides: retry or proceed
    graph.add_conditional_edges(
        "critic",
        critic_routing,
        {
            "retry_search": "searcher",
            "approved": "writer",
            "max_retry": "writer",
        }
    )

    graph.add_edge("writer", END)

    return graph.compile()
```

---

## Phase 6: UI

### 6.1 `src/ui/app.py`

Streamlit dashboard. Xem skeleton code trong [TECH_STACK.md](./TECH_STACK.md).

**Priority order cho UI elements:**
1. ⭐ Live agent status panel (real-time) — phần "wow" của demo
2. ⭐ Final report viewer + Markdown export
3. Paper list với relevance score badges
4. Contradiction panel
5. Config sidebar
6. PDF export (nice-to-have)

**Key pattern:** Dùng `graph.stream()` để nhận events real-time, update Streamlit containers bằng `st.empty()`.

---

## Checklist tổng hợp

| Phase | Files | Acceptance Criteria |
|-------|-------|--------------------|
| 1 | config, schemas, llm_factory, prompts | `pytest tests/test_models/` pass |
| 2 | arxiv_tool, semantic_scholar, pdf_loader, vector_store | `pytest tests/test_tools/ -m "not integration"` pass |
| 3 | state, conditions | Import không lỗi, types đúng |
| 4 | 6 agent files | `pytest tests/test_agents/` pass (mock LLM) |
| 5 | workflow | Graph compile và visualize (`.get_graph().draw_ascii()`) |
| 6 | app.py | Streamlit runs, nhập question và chạy pipeline |
