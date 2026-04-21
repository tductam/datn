# CLAUDE.md — Master Instructions for AI Coding

> **Đọc file này TRƯỚC KHI viết bất kỳ code nào.** File này chứa toàn bộ context, rules, và patterns cần thiết để AI coding tools sinh code đúng cho project.

---

## Project Overview

**Tên đề tài:** Thiết kế và triển khai hệ thống đa tác tử tổng hợp tri thức khoa học sử dụng Retrieval-Augmented Generation

**English:** Design and Implementation of a Multi-Agent System for Automated Scientific Research Synthesis

**Mô tả:** Hệ thống multi-agent nhận câu hỏi nghiên cứu → tự động tìm papers từ ArXiv/Semantic Scholar → tóm tắt → phát hiện mâu thuẫn → tổng hợp báo cáo có trích dẫn. Xây dựng bằng LangGraph (state machine) + LangChain + ChromaDB. Điểm đặc trưng: Critic agent trigger retry loop khi evidence chưa đủ.

**Loại project:** Capstone / Final Year Project — AI Engineering, 2025–2026

---

## Tech Stack (không thay đổi nếu không có chỉ thị)

| Component | Technology | Version |
|-----------|-----------|---------|
| Agent orchestration | LangGraph | ≥0.2.0 |
| LLM abstractions | LangChain | ≥0.3.0 |
| LLM backbone (default) | OpenAI GPT-4o | via langchain-openai |
| LLM backbone (alt) | Claude 3.5 Sonnet | via langchain-anthropic |
| LLM backbone (local) | Llama-3 via Ollama | via langchain-ollama |
| Vector database | ChromaDB | ≥0.5.0 |
| Metadata storage | SQLite via SQLAlchemy | ≥2.0.0 |
| Web UI | Streamlit | ≥1.38.0 |
| Data validation | Pydantic v2 | ≥2.0.0 |
| Testing | pytest + pytest-asyncio | ≥8.0.0 |
| Language | Python | ≥3.11 |

---

## Architecture — 6 Agents + LangGraph

```
User Question
    │
    ▼
┌──────────┐    ┌──────────┐    ┌──────────────┐
│ Planner  │───▶│ Searcher │───▶│ Memory Agent │
│  Agent   │    │  Agent   │    │  (Chroma DB) │
└──────────┘    └──────────┘    └──────┬───────┘
                     ▲                 │
                     │ retry           ▼
                ┌────┴────────────────────────┐
                │       Critic Agent          │
                │ (contradiction + confidence)│
                └──────────────┬──────────────┘
                               │ approved
                               ▼
                        ┌──────────┐
                        │  Writer  │
                        │  Agent   │
                        └──────────┘
                               │
                               ▼
                        Structured Report
```

**Luồng xử lý:** Planner → Searcher → Memory → Summarizer → Critic → (retry hoặc) Writer → END

**Điểm quan trọng:** Critic có thể route ngược về Searcher (tối đa 3 lần) nếu phát hiện topics thiếu evidence.

---

## Project File Structure

```
research-agent/
├── CLAUDE.md                    # FILE NÀY — đọc đầu tiên
├── .cursorrules                 # Rules cho Cursor AI
├── .env.example                 # Template environment variables
├── requirements.txt             # Python dependencies
├── docker-compose.yml           # ChromaDB container
│
├── src/
│   ├── __init__.py
│   ├── config.py                # Environment config — KHÔNG hardcode values
│   │
│   ├── agents/                  # 1 file per agent
│   │   ├── __init__.py
│   │   ├── planner.py           # Phân tích câu hỏi → search queries
│   │   ├── searcher.py          # Tìm papers từ ArXiv/S2
│   │   ├── memory.py            # Check papers đã xử lý trong Chroma
│   │   ├── summarizer.py        # Tóm tắt papers → PaperSummary
│   │   ├── critic.py            # Đánh giá quality, phát hiện contradiction
│   │   └── writer.py            # Tổng hợp báo cáo cuối
│   │
│   ├── graph/                   # LangGraph wiring
│   │   ├── __init__.py
│   │   ├── state.py             # ResearchState TypedDict
│   │   ├── workflow.py          # Graph nodes + edges — KHÔNG có logic ở đây
│   │   └── conditions.py        # Conditional edge functions
│   │
│   ├── tools/                   # External API wrappers — pure functions
│   │   ├── __init__.py
│   │   ├── arxiv_tool.py        # ArXiv search
│   │   ├── semantic_scholar.py  # Semantic Scholar API
│   │   ├── pdf_loader.py        # PDF text extraction
│   │   └── vector_store.py      # ChromaDB operations
│   │
│   ├── models/                  # Data models — KHÔNG có business logic
│   │   ├── __init__.py
│   │   ├── schemas.py           # Pydantic models (Paper, PaperSummary, etc.)
│   │   ├── prompts.py           # Prompt templates cho agents
│   │   └── llm_factory.py       # LLM provider factory
│   │
│   └── ui/
│       ├── __init__.py
│       └── app.py               # Streamlit dashboard
│
├── tests/
│   ├── __init__.py
│   ├── conftest.py              # Shared fixtures
│   ├── test_agents/             # Unit tests (mock LLM)
│   ├── test_tools/              # Integration tests (real API)
│   └── evaluation/              # Benchmark suite
│       ├── benchmark_questions.json
│       ├── contradiction_benchmark.json
│       └── eval_runner.py
│
├── data/                        # Runtime data (gitignored)
│   ├── chroma/                  # Vector DB storage
│   └── metadata.db              # SQLite
│
└── docs/                        # Tài liệu project
    ├── research-agent-docs/     # Bộ tài liệu này
    └── report/                  # Báo cáo đồ án
```

---

## 🚨 Coding Rules — BẮT BUỘC tuân theo

### Rule 1: Async everywhere
```python
# ✅ ĐÚNG
async def searcher_node(state: ResearchState) -> ResearchState:
    results = await arxiv_tool.search(query)
    return {**state, "raw_papers": results}

# ❌ SAI — blocking call
def searcher_node(state: ResearchState) -> ResearchState:
    results = arxiv_tool.search(query)  # BLOCKING
```

### Rule 2: Immutable state — KHÔNG mutate
```python
# ✅ ĐÚNG — tạo dict mới
return {**state, "raw_papers": new_papers, "search_iterations": state["search_iterations"] + 1}

# ❌ SAI — mutate trực tiếp
state["raw_papers"] = new_papers
return state
```

### Rule 3: Structured output — LUÔN JSON + Pydantic validation
```python
# ✅ ĐÚNG
llm = ChatOpenAI(model="gpt-4o", response_format={"type": "json_object"})
result = await llm.ainvoke(prompt)
parsed = json.loads(result.content)
validated = OutputSchema(**parsed)

# ❌ SAI — parse free-form text
result = await llm.ainvoke(prompt)
# regex parsing hoặc string splitting...
```

### Rule 4: Agent isolation — mỗi agent chỉ import tools của mình
```python
# ✅ searcher.py chỉ import search tools
from src.tools.arxiv_tool import search_arxiv
from src.tools.semantic_scholar import search_papers

# ❌ searcher KHÔNG được import
from src.tools.vector_store import embed_and_store  # KHÔNG!
```

### Rule 5: Graceful error handling — KHÔNG crash pipeline
```python
# ✅ ĐÚNG
async def load_pdf_safe(url: str) -> str:
    try:
        return await pdf_loader.load(url)
    except Exception as e:
        logger.warning(f"PDF load failed for {url}: {e}")
        return ""  # fallback

# ❌ SAI — để exception propagate
async def load_pdf(url: str) -> str:
    return await pdf_loader.load(url)  # crash nếu fail
```

### Rule 6: Logging ở MỌI node
```python
import logging
logger = logging.getLogger(__name__)

async def critic_node(state: ResearchState) -> ResearchState:
    logger.info(f"Critic starting, iteration {state['critique_iterations']}")
    # ... logic ...
    logger.info(f"Critic done. Approved: {approved}")
```

### Rule 7: Prompts KHÔNG viết trong agent files
```python
# ✅ ĐÚNG — import từ prompts.py
from src.models.prompts import PLANNER_PROMPT

# ❌ SAI — hardcode prompt trong agent
PROMPT = """You are a research planner..."""  # KHÔNG viết ở đây
```

### Rule 8: Config KHÔNG hardcode
```python
# ✅ ĐÚNG — import từ config.py
from src.config import LLM_MODEL, MAX_CRITIQUE_ITERATIONS

# ❌ SAI — hardcode giá trị
model = "gpt-4o"  # KHÔNG
max_retries = 3    # KHÔNG
```

---

## Naming Conventions

### Files
| Type | Convention | Example |
|------|-----------|---------|
| Agent files | `snake_case.py` | `searcher.py`, `memory.py` |
| Tool files | `snake_case.py` | `arxiv_tool.py`, `pdf_loader.py` |
| Test files | `test_<module>.py` | `test_searcher.py` |
| Config | `config.py` | single file |

### Functions
| Type | Convention | Example |
|------|-----------|---------|
| Agent node | `<agent>_node` | `planner_node()`, `critic_node()` |
| Tool function | `<verb>_<noun>` | `search_arxiv()`, `load_pdf()` |
| Condition function | `<agent>_routing` | `critic_routing()` |
| Helper | `<verb>_<noun>` | `deduplicate_papers()` |

### Classes
| Type | Convention | Example |
|------|-----------|---------|
| Pydantic models | `PascalCase` | `Paper`, `PaperSummary`, `ResearchState` |
| Enums | `PascalCase` | `DepthLevel`, `PaperSource` |

### Variables
| Type | Convention | Example |
|------|-----------|---------|
| Constants | `UPPER_SNAKE_CASE` | `MAX_CRITIQUE_ITERATIONS` |
| State fields | `snake_case` | `raw_papers`, `search_iterations` |
| Logger | `logger` | `logger = logging.getLogger(__name__)` |

---

## Import Ordering

Mọi file Python tuân theo thứ tự import:

```python
# 1. Standard library
import json
import logging
import asyncio
from typing import List, Optional
from datetime import datetime

# 2. Third-party packages
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field
import chromadb

# 3. Local imports — project modules
from src.config import LLM_MODEL, OPENAI_API_KEY
from src.graph.state import ResearchState
from src.models.schemas import Paper, PaperSummary
from src.models.prompts import SEARCHER_PROMPT
```

---

## Agent Node Pattern — template cho mọi agent

```python
# src/agents/<agent_name>.py
import json
import logging
from typing import Dict, Any

from src.graph.state import ResearchState
from src.models.schemas import <OutputModel>
from src.models.prompts import <AGENT>_PROMPT
from src.models.llm_factory import get_llm
from src.config import <relevant_configs>

logger = logging.getLogger(__name__)

async def <agent_name>_node(state: ResearchState) -> Dict[str, Any]:
    """
    <Mô tả vai trò agent trong 1 câu>
    
    Input từ state: <liệt kê fields agent đọc>
    Output vào state: <liệt kê fields agent ghi>
    """
    logger.info(f"[<AgentName>] Starting")
    
    # 1. Extract input từ state
    input_data = state["<relevant_field>"]
    
    # 2. Build prompt
    prompt = <AGENT>_PROMPT.format(<variables>)
    
    # 3. Call LLM / tools
    llm = get_llm()
    result = await llm.ainvoke(prompt)
    
    # 4. Parse + validate output
    parsed = json.loads(result.content)
    validated = <OutputModel>(**parsed)
    
    # 5. Return new state (KHÔNG mutate)
    logger.info(f"[<AgentName>] Done: <summary>")
    return {"<output_field>": validated}
```

---

## LLM Call Pattern — với retry

```python
from tenacity import retry, stop_after_attempt, wait_exponential

@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=10))
async def call_llm_with_retry(llm, prompt: str) -> dict:
    result = await llm.ainvoke(prompt)
    parsed = json.loads(result.content)
    return parsed
```

---

## Pydantic Models — tham khảo nhanh

```python
Paper           # id, title, authors, abstract, year, pdf_url, source
PaperSummary    # paper_id, title, relevance_score, key_findings, methodology, limitations, claims
Claim           # text, metric, value, dataset, confidence
Contradiction   # paper_a_id, paper_b_id, claim_a, claim_b, severity, explanation
ResearchConfig  # depth, max_papers, year_from, preferred_sources, language
Report          # research_question, executive_summary, key_findings, contradictions, raw_markdown
ResearchState   # TypedDict — shared state cho LangGraph
```

Chi tiết schemas → xem [DATA_FLOW.md](./DATA_FLOW.md)

---

## Environment Variables

```bash
# Bắt buộc
OPENAI_API_KEY=sk-...

# Optional
ANTHROPIC_API_KEY=sk-ant-...
LLM_PROVIDER=openai              # openai | anthropic | ollama
LLM_MODEL=gpt-4o
SEMANTIC_SCHOLAR_API_KEY=
CHROMA_PATH=./data/chroma
SQLITE_PATH=./data/metadata.db
MAX_CRITIQUE_ITERATIONS=3
MAX_PAPERS_PER_SEARCH=10
MIN_RELEVANCE_THRESHOLD=0.6
```

---

## KHÔNG được làm (Anti-patterns)

- ❌ `time.sleep()` — dùng `asyncio.sleep()` trong async context
- ❌ Hardcode API keys trong code
- ❌ Agent gọi tool của agent khác
- ❌ Mutate `state` dict trực tiếp
- ❌ Bỏ qua exceptions trong tool calls
- ❌ Viết prompts dài trong agent files — để trong `prompts.py`
- ❌ Gọi LLM trực tiếp từ `workflow.py` — chỉ define graph structure
- ❌ Import circular — agents không import lẫn nhau
- ❌ Dùng `print()` thay cho `logger`
- ❌ Return raw LLM output — luôn validate qua Pydantic

---

## Git Workflow

```bash
# Branch naming
feature/<module>       # feature/searcher-agent
fix/<issue>           # fix/pdf-loader-timeout
test/<component>      # test/critic-evaluation

# Commit message format
<type>(<scope>): <description>

# Examples:
feat(agents): implement searcher agent with ArXiv integration
fix(tools): handle PDF download timeout gracefully
test(critic): add contradiction detection unit tests
docs(architecture): update state machine diagram
refactor(graph): simplify critic routing conditions
```

---

## Tài liệu liên quan

| File | Mục đích | Đọc khi |
|------|---------|---------|
| [ARCHITECTURE.md](./ARCHITECTURE.md) | Kiến trúc chi tiết + LangGraph state machine | Thiết kế workflow |
| [AGENTS.md](./AGENTS.md) | System prompt, tools, I/O của 6 agents | Viết agent code |
| [TECH_STACK.md](./TECH_STACK.md) | Lý do chọn công nghệ + code snippets | Setup, chọn alternatives |
| [DATA_FLOW.md](./DATA_FLOW.md) | Pydantic schemas + state transitions | Viết schemas.py |
| [EVALUATION.md](./EVALUATION.md) | Metrics, benchmark, LLM-as-judge | Sprint 5 — đo quality |
| [ROADMAP.md](./ROADMAP.md) | Sprint plan + câu hỏi hội đồng | Lập kế hoạch |
| [PROMPTS_CATALOG.md](./PROMPTS_CATALOG.md) | Tất cả prompt templates | Viết prompts.py |
| [IMPLEMENTATION_GUIDE.md](./IMPLEMENTATION_GUIDE.md) | Hướng dẫn implement từng file | Khi bắt đầu code |
| [ERROR_HANDLING.md](./ERROR_HANDLING.md) | Error scenarios + recovery | Debug, handle errors |
| [TESTING_GUIDE.md](./TESTING_GUIDE.md) | Test patterns + fixtures | Viết tests |
| [GLOSSARY.md](./GLOSSARY.md) | Thuật ngữ domain | Tham khảo nhanh |
| [AI_CODING_CONTEXT.md](./AI_CODING_CONTEXT.md) | Coding patterns chi tiết | Tham khảo patterns |
