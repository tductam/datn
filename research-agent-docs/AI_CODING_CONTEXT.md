# AI_CODING_CONTEXT.md — Context cho AI Coding Tools

> File này dành riêng cho Cursor, Claude Code, GitHub Copilot. Đọc file này trước khi viết bất kỳ code nào trong project.
>
> **Xem thêm:** [CLAUDE.md](./CLAUDE.md) (master instructions), [IMPLEMENTATION_GUIDE.md](./IMPLEMENTATION_GUIDE.md) (step-by-step), [PROMPTS_CATALOG.md](./PROMPTS_CATALOG.md) (all prompts), [ERROR_HANDLING.md](./ERROR_HANDLING.md) (error patterns), [TESTING_GUIDE.md](./TESTING_GUIDE.md) (test guide), [GLOSSARY.md](./GLOSSARY.md) (domain terms)

---

## Mô tả dự án trong 3 câu

Đây là hệ thống multi-agent cho phép user nhập câu hỏi nghiên cứu, hệ thống tự động tìm papers từ ArXiv/Semantic Scholar, tóm tắt, phát hiện mâu thuẫn, và tổng hợp báo cáo. Được xây dựng bằng LangGraph (state machine orchestration) + LangChain + Chroma DB. Điểm đặc trưng là Critic agent có thể trigger retry loop nếu evidence chưa đủ.

---

## Nguyên tắc coding bắt buộc

### 1. Tất cả agents dùng async/await

```python
# ĐÚNG
async def searcher_node(state: ResearchState) -> ResearchState:
    results = await arxiv_tool.search(query)
    return {**state, "raw_papers": results}

# SAI — blocking call trong async context
def searcher_node(state: ResearchState) -> ResearchState:
    results = arxiv_tool.search(query)  # blocking
    ...
```

### 2. Luôn return state mới, không mutate

```python
# ĐÚNG — spread operator, tạo dict mới
return {**state, "raw_papers": new_papers, "search_iterations": state["search_iterations"] + 1}

# SAI — mutate state trực tiếp
state["raw_papers"] = new_papers
return state
```

### 3. Tất cả LLM calls phải có structured output (JSON)

```python
# ĐÚNG — response_format enforcement
llm = ChatOpenAI(model="gpt-4o", response_format={"type": "json_object"})
result = await llm.ainvoke(prompt)
parsed = json.loads(result.content)
validated = OutputSchema(**parsed)    # Pydantic validation

# SAI — parse free-form text
result = await llm.ainvoke(prompt)
# ... regex parsing hoặc string splitting
```

### 4. Mỗi agent chỉ import tools của mình

```python
# src/agents/searcher.py
# ĐÚNG — chỉ import search tools
from src.tools.arxiv_tool import search_arxiv
from src.tools.semantic_scholar import search_papers

# SAI — searcher không được dùng vector store
from src.tools.vector_store import embed_and_store  # KHÔNG được
```

### 5. Error handling không được crash pipeline

```python
# ĐÚNG — graceful degradation
async def load_pdf_safe(url: str) -> str:
    try:
        return await pdf_loader.load(url)
    except Exception as e:
        logger.warning(f"PDF load failed for {url}: {e}")
        return ""   # fallback về empty string, summarizer dùng abstract

# SAI — để exception propagate
async def load_pdf(url: str) -> str:
    return await pdf_loader.load(url)  # crash nếu PDF unavailable
```

### 6. Logging ở mọi node

```python
import logging
logger = logging.getLogger(__name__)

async def critic_node(state: ResearchState) -> ResearchState:
    logger.info(f"Critic starting, iteration {state['critique_iterations']}")
    logger.info(f"Analyzing {len(state['summaries'])} summaries")
    # ...
    logger.info(f"Critic done. Approved: {approved}. Low-conf topics: {low_conf}")
```

---

## File structure — đặt code ở đâu

```
src/
├── agents/          → 1 file per agent, chỉ chứa node function + prompt
├── graph/           → LangGraph wiring (state, workflow, conditions)
├── tools/           → External API wrappers, pure functions
├── models/          → Pydantic schemas + prompt templates (không có logic)
└── ui/              → Streamlit app (không import từ agents trực tiếp, dùng qua graph)

tests/
├── test_agents/     → Unit test từng agent (mock LLM calls)
├── test_tools/      → Integration test tools (gọi thật API, mark với @pytest.mark.integration)
└── evaluation/      → Benchmark scripts (chạy thật, tốn tiền API)
```

---

## Các patterns hay dùng

### Pattern 1: Node function signature chuẩn

```python
# src/agents/[agent_name].py
from src.graph.state import ResearchState
from src.models.schemas import OutputModel
from src.models.prompts import AGENT_PROMPT
import logging, json

logger = logging.getLogger(__name__)

async def [agent_name]_node(state: ResearchState) -> ResearchState:
    logger.info(f"[AgentName] starting")

    # 1. Extract input từ state
    input_data = state["relevant_field"]

    # 2. Call LLM hoặc tool
    result = await do_work(input_data)

    # 3. Validate output
    validated = OutputModel(**result)

    # 4. Return new state
    logger.info(f"[AgentName] done: {summary_of_result}")
    return {**state, "output_field": validated}
```

### Pattern 2: LLM call với retry

```python
from tenacity import retry, stop_after_attempt, wait_exponential

@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=10))
async def call_llm_with_retry(llm, prompt: str) -> dict:
    result = await llm.ainvoke(prompt)
    parsed = json.loads(result.content)
    return parsed
```

### Pattern 3: Parallel tool calls

```python
import asyncio

async def searcher_node(state: ResearchState) -> ResearchState:
    queries = state["search_queries"]

    # Chạy tất cả queries song song
    tasks = [search_arxiv(q) for q in queries]
    results = await asyncio.gather(*tasks, return_exceptions=True)

    # Filter out exceptions
    valid_results = [r for r in results if not isinstance(r, Exception)]
    papers = [p for sublist in valid_results for p in sublist]

    return {**state, "raw_papers": deduplicate(papers)}
```

### Pattern 4: Chroma operations

```python
# Embed và lưu
def store_summary(paper_id: str, summary: PaperSummary):
    collection.add(
        documents=[summary.model_dump_json()],
        ids=[paper_id],
        metadatas=[{"title": summary.title, "year": summary.year}]
    )

# Check existence (batch)
def get_existing_ids(ids: List[str]) -> List[str]:
    results = collection.get(ids=ids, include=[])
    return results["ids"]

# Retrieve summary
def get_summary(paper_id: str) -> Optional[PaperSummary]:
    results = collection.get(ids=[paper_id], include=["documents"])
    if results["documents"]:
        return PaperSummary.model_validate_json(results["documents"][0])
    return None
```

---

## Environment variables cần thiết

```python
# src/config.py — import từ đây, không hardcode
import os
from dotenv import load_dotenv
load_dotenv()

OPENAI_API_KEY = os.environ["OPENAI_API_KEY"]
ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY")
LLM_PROVIDER = os.environ.get("LLM_PROVIDER", "openai")
LLM_MODEL = os.environ.get("LLM_MODEL", "gpt-4o")

CHROMA_PATH = os.environ.get("CHROMA_PATH", "./data/chroma")
SQLITE_PATH = os.environ.get("SQLITE_PATH", "./data/metadata.db")

MAX_CRITIQUE_ITERATIONS = int(os.environ.get("MAX_CRITIQUE_ITERATIONS", "3"))
MAX_PAPERS_PER_SEARCH = int(os.environ.get("MAX_PAPERS_PER_SEARCH", "10"))
MIN_RELEVANCE_THRESHOLD = float(os.environ.get("MIN_RELEVANCE_THRESHOLD", "0.6"))
```

---

## Những thứ KHÔNG làm

- Không dùng `time.sleep()` — dùng `asyncio.sleep()` trong async context
- Không hardcode API keys trong code
- Không để agent gọi tool của agent khác
- Không mutate `state` dict trực tiếp — luôn return `{**state, ...}`
- Không bỏ qua exceptions trong tool calls — log và handle gracefully
- Không viết prompts dài trong agent files — để trong `prompts.py`
- Không gọi LLM trực tiếp từ `workflow.py` — chỉ define graph structure ở đó

---

## Cách test

```bash
# Unit tests (nhanh, không gọi API thật)
pytest tests/test_agents/ -v

# Integration tests (gọi API thật, cần API keys)
pytest tests/test_tools/ -v -m integration

# Full evaluation (chạy lâu, tốn tiền)
python tests/evaluation/eval_runner.py --component searcher

# Chạy UI local
streamlit run src/ui/app.py
```

---

## Câu hỏi thường gặp khi code

**Q: Agent X cần dữ liệu từ Agent Y, làm thế nào?**
A: Không gọi trực tiếp. Để LangGraph pass qua shared state. X đọc từ `state["field_populated_by_Y"]`.

**Q: LLM trả về JSON invalid, xử lý thế nào?**
A: Dùng `try/except json.JSONDecodeError`, retry tối đa 3 lần với `tenacity`. Nếu vẫn fail, log error và return safe default. Chi tiết → [ERROR_HANDLING.md](./ERROR_HANDLING.md)

**Q: Chroma trả về kết quả sai, debug thế nào?**
A: Check `collection.count()` để biết có bao nhiêu documents. Dùng `collection.peek()` xem vài documents đầu. Kiểm tra embedding function có khớp không.

**Q: LangGraph graph không chạy được, lỗi gì?**
A: Check `graph.get_graph().draw_ascii()` để visualize graph. Đảm bảo tất cả nodes được add trước khi add edges. Entry point phải được set.

---

## Naming Conventions

| Type | Convention | Example |
|------|-----------|--------|
| Agent files | `snake_case.py` | `searcher.py`, `memory.py` |
| Agent node functions | `<agent>_node()` | `planner_node()`, `critic_node()` |
| Tool functions | `<verb>_<noun>()` | `search_arxiv()`, `load_pdf()` |
| Routing functions | `<agent>_routing()` | `critic_routing()` |
| Pydantic models | `PascalCase` | `Paper`, `PaperSummary` |
| Constants | `UPPER_SNAKE_CASE` | `MAX_CRITIQUE_ITERATIONS` |
| Logger | `logger` | `logger = logging.getLogger(__name__)` |
| Test files | `test_<module>.py` | `test_searcher.py` |

---

## Import Ordering

Mọi file Python tuân theo thứ tự:

```python
# 1. Standard library
import json
import logging
import asyncio
from typing import List, Optional

# 2. Third-party packages
from langchain_openai import ChatOpenAI
from pydantic import BaseModel
import chromadb

# 3. Local imports
from src.config import LLM_MODEL
from src.graph.state import ResearchState
from src.models.schemas import Paper
from src.models.prompts import PLANNER_PROMPT
```

---

## Git Workflow

```bash
# Branch naming
feature/<module>       # feature/searcher-agent
fix/<issue>           # fix/pdf-loader-timeout
test/<component>      # test/critic-evaluation

# Commit format: <type>(<scope>): <description>
feat(agents): implement searcher agent with ArXiv integration
fix(tools): handle PDF download timeout gracefully
test(critic): add contradiction detection unit tests
docs(readme): update documentation links
refactor(graph): simplify critic routing conditions
```

---

## Dependency Injection Pattern — LLM

```python
# ✅ ĐÚNG — factory function, có thể mock trong tests
from src.models.llm_factory import get_llm

async def planner_node(state: ResearchState) -> dict:
    llm = get_llm()  # factory — dễ mock
    result = await llm.ainvoke(prompt)
    ...

# ❌ SAI — hardcode LLM creation
from langchain_openai import ChatOpenAI

async def planner_node(state: ResearchState) -> dict:
    llm = ChatOpenAI(model="gpt-4o")  # khó mock, khó swap provider
    ...
```

---

## Tài liệu liên quan

| File | Mục đích |
|------|----------|
| [CLAUDE.md](./CLAUDE.md) | Master instructions — đọc đầu tiên |
| [IMPLEMENTATION_GUIDE.md](./IMPLEMENTATION_GUIDE.md) | Hướng dẫn implement từng file |
| [PROMPTS_CATALOG.md](./PROMPTS_CATALOG.md) | Tất cả prompt templates |
| [ERROR_HANDLING.md](./ERROR_HANDLING.md) | Error scenarios + recovery |
| [TESTING_GUIDE.md](./TESTING_GUIDE.md) | Test patterns + fixtures |
| [GLOSSARY.md](./GLOSSARY.md) | Thuật ngữ domain |
