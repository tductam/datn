# DATA_FLOW.md — Luồng dữ liệu End-to-End

## Tổng quan luồng dữ liệu

```
User Input
    │
    ▼
[1] Planner Agent
    Input:  research_question (str), config (dict)
    Output: subtopics (List[str]), search_queries (List[str])
    │
    ▼
[2] Searcher Agent
    Input:  search_queries (List[str])
    Output: raw_papers (List[Paper])  ← từ ArXiv + Semantic Scholar
    │
    ▼
[3] Memory Agent
    Input:  raw_papers (List[Paper])
    Output: new_papers (List[Paper])       ← chưa xử lý bao giờ
            cached_summaries (List[PaperSummary])  ← đã có trong DB
    │
    ▼
[4] Summarizer Agent
    Input:  new_papers (List[Paper])
    Output: new_summaries (List[PaperSummary])  ← + lưu vào Chroma
    │       (merge với cached_summaries)
    ▼
[5] Critic Agent
    Input:  all_summaries (List[PaperSummary]), subtopics (List[str])
    Output: contradictions (List[Contradiction])
            low_confidence_topics (List[str])
            critic_approved (bool)
    │
    ├─── [approved = False] ──▶ back to [2] Searcher (retry)
    │
    └─── [approved = True] ───▶
[6] Writer Agent
    Input:  all_summaries, contradictions, research_question
    Output: final_report (Report)
    │
    ▼
Display in Streamlit UI + Export
```

---

## Pydantic Schemas — cấu trúc dữ liệu

```python
# src/models/schemas.py
from pydantic import BaseModel, Field
from typing import List, Optional
from datetime import datetime

class Paper(BaseModel):
    id: str                        # "arxiv:2310.11511" hoặc "s2:abc123"
    title: str
    authors: List[str]
    abstract: str
    year: int
    pdf_url: Optional[str] = None
    source: str                    # "arxiv" | "semantic_scholar" | "web"
    citation_count: Optional[int] = None

class Claim(BaseModel):
    text: str
    metric: Optional[str] = None   # "accuracy", "F1", "BLEU"...
    value: Optional[float] = None  # số liệu cụ thể nếu có
    dataset: Optional[str] = None  # dataset được dùng
    confidence: str = "medium"     # "high" | "medium" | "low"

class PaperSummary(BaseModel):
    paper_id: str
    title: str
    relevance_score: float         # 0.0 – 1.0
    key_findings: List[str]
    methodology: str
    limitations: List[str]
    datasets_used: List[str]
    claims: List[Claim]
    processed_at: datetime = Field(default_factory=datetime.now)

class Contradiction(BaseModel):
    paper_a_id: str
    paper_b_id: str
    claim_a: Claim
    claim_b: Claim
    severity: str                  # "high" | "medium" | "low"
    explanation: str               # LLM-generated explanation

class ResearchConfig(BaseModel):
    depth: str = "standard"        # "quick" | "standard" | "comprehensive"
    max_papers: int = 15
    year_from: int = 2020
    preferred_sources: List[str] = ["arxiv", "semantic_scholar"]
    language: str = "en"

class Report(BaseModel):
    research_question: str
    executive_summary: str
    key_findings: List[str]
    contradictions: List[Contradiction]
    research_gaps: List[str]
    papers_analyzed: int
    confidence_score: float
    generated_at: datetime = Field(default_factory=datetime.now)
    raw_markdown: str              # full report as markdown string
```

---

## Luồng dữ liệu chi tiết — từng bước

### Bước 1: User → Planner

```python
# Input từ Streamlit form
initial_state = ResearchState(
    research_question="What are the limitations of RAG in multi-hop reasoning?",
    config=ResearchConfig(depth="comprehensive", max_papers=20, year_from=2022),
    # Tất cả fields còn lại = None/empty, sẽ được fill dần
    subtopics=[],
    search_queries=[],
    raw_papers=[],
    ...
)
```

### Bước 2: Planner → Searcher

Planner gọi LLM với structured output:
```python
# Prompt → JSON response → validate với Pydantic
planner_output = llm.invoke(
    planner_prompt.format(question=state["research_question"]),
    response_format={"type": "json_object"}
)
# Parse JSON → update state["subtopics"], state["search_queries"]
```

### Bước 3: Searcher → Memory

```python
# Searcher thực thi queries song song (asyncio.gather)
async def run_searches(queries: List[str]) -> List[Paper]:
    tasks = [arxiv_search(q) for q in queries]
    results = await asyncio.gather(*tasks)
    return deduplicate(flatten(results))
```

### Bước 4: Memory → Summarizer

```python
# Memory tách papers thành 2 nhóm
all_papers = state["raw_papers"]
existing_ids = chroma.get_existing_ids([p.id for p in all_papers])

new_papers = [p for p in all_papers if p.id not in existing_ids]
# Cached summaries được load từ Chroma, không cần LLM call lại
cached = [chroma.get_summary(pid) for pid in existing_ids]
```

### Bước 5: Summarizer → Chroma

```python
# Với mỗi new paper:
for paper in new_papers:
    # 1. Load PDF nếu cần
    if needs_full_text(paper):
        full_text = pdf_loader.load(paper.pdf_url)
    else:
        full_text = paper.abstract

    # 2. LLM summarize → PaperSummary
    summary = summarizer_llm.invoke(
        summarizer_prompt.format(text=full_text, question=research_question)
    )

    # 3. Embed và lưu vào Chroma
    chroma.add(
        document=summary.json(),
        metadata={"paper_id": paper.id, "title": paper.title},
        id=paper.id
    )
```

### Bước 6: Critic routing logic

```python
def critic_routing(state: ResearchState) -> str:
    iters = state.get("critique_iterations", 0)

    if iters >= 3:
        return "max_retry"    # đã thử đủ 3 lần

    low_conf = state.get("low_confidence_topics", [])
    if low_conf:
        return "retry_search"  # còn topic thiếu evidence

    return "approved"
```

### Bước 7: Writer → Output

```python
# Writer nhận toàn bộ summaries + contradictions
# Output: Report object với raw_markdown field

# Sau đó Streamlit hiển thị:
st.markdown(report.raw_markdown)

# Export options:
col1, col2 = st.columns(2)
with col1:
    st.download_button(
        "Download Markdown",
        data=report.raw_markdown,
        file_name="research_report.md"
    )
with col2:
    pdf_bytes = markdown_to_pdf(report.raw_markdown)
    st.download_button(
        "Download PDF",
        data=pdf_bytes,
        file_name="research_report.pdf"
    )
```

---

## State transitions — toàn bộ lifecycle

```
Initial State:
  research_question = "..."
  All other fields = empty

After Planner:
  + subtopics = ["RAG basics", "Multi-hop challenges", ...]
  + search_queries = ["RAG multi-hop 2023", ...]

After Searcher (iteration 1):
  + raw_papers = [Paper(id="arxiv:...", ...), ...]  # 20+ papers
  + search_iterations = 1

After Memory:
  + new_papers = [...]          # chưa trong DB
  + already_processed = [...]   # IDs đã có
  + summaries = [...cached...]  # từ DB

After Summarizer:
  + summaries = [...cached... + ...new...]  # tất cả

After Critic (iteration 1, not approved):
  + contradictions = [Contradiction(...)]
  + low_confidence_topics = ["Solutions to multi-hop"]
  + critic_approved = False
  + critique_iterations = 1

→ ROUTE: retry_search

After Searcher (iteration 2):
  + raw_papers = [... + new papers on "Solutions"]
  + search_iterations = 2

... (repeat Memory → Summarizer → Critic)

After Critic (iteration 2, approved):
  + contradictions = [Contradiction(...)]
  + low_confidence_topics = []   # rỗng
  + critic_approved = True
  + critique_iterations = 2

→ ROUTE: approved

After Writer:
  + final_report = Report(
      executive_summary="...",
      key_findings=[...],
      contradictions=[...],
      confidence_score=0.84,
      raw_markdown="# Research Synthesis..."
    )

→ END
```
