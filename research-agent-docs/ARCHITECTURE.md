# ARCHITECTURE.md — Kiến trúc hệ thống

## Tổng quan kiến trúc

Hệ thống được xây dựng theo mô hình **Hierarchical Multi-Agent System** với LangGraph quản lý state machine. Không phải pipeline tuyến tính A→B→C mà là một **graph có điều kiện** — Critic agent có thể điều hướng lại về Searcher nếu kết quả chưa đủ.

```
┌─────────────────────────────────────────────────────────┐
│                     USER INTERFACE                       │
│              Streamlit Dashboard (app.py)                │
│   [Live agent status] [Paper list] [Contradiction log]   │
└────────────────────────┬────────────────────────────────┘
                         │ research question + config
                         ▼
┌─────────────────────────────────────────────────────────┐
│                   ORCHESTRATION LAYER                    │
│                  LangGraph Workflow                      │
│                                                          │
│  ┌──────────┐    ┌──────────┐    ┌──────────────────┐   │
│  │ Planner  │───▶│ Searcher │───▶│   Summarizer     │   │
│  │  Agent   │    │  Agent   │    │     Agent        │   │
│  └──────────┘    └──────────┘    └────────┬─────────┘   │
│                       ▲                   │              │
│                       │ retry             ▼              │
│                  ┌────┴─────────────────────────────┐   │
│                  │         Critic Agent              │   │
│                  │  (contradiction + confidence)     │   │
│                  └──────────────────────┬────────────┘   │
│                                         │ approved        │
│                                         ▼              │
│                                  ┌──────────┐          │
│                                  │  Writer  │          │
│                                  │  Agent   │          │
│                                  └──────────┘          │
└────────────────────────┬────────────────────────────────┘
                         │
        ┌────────────────┼────────────────┐
        ▼                ▼                ▼
┌──────────────┐ ┌──────────────┐ ┌──────────────┐
│  TOOL LAYER  │ │ STORAGE LAYER│ │  MODEL LAYER │
│              │ │              │ │              │
│ ArXiv API    │ │ Chroma DB    │ │ OpenAI GPT-4o│
│ Semantic     │ │ (vectors)    │ │   or         │
│  Scholar API │ │              │ │ Claude 3.5   │
│ PDF Loader   │ │ SQLite       │ │  Sonnet      │
│ Web Search   │ │ (metadata)   │ │              │
└──────────────┘ └──────────────┘ └──────────────┘
```

---

## LangGraph State Machine

### State Schema

```python
# src/graph/state.py
from typing import TypedDict, Annotated, List, Optional
from langgraph.graph.message import add_messages

class ResearchState(TypedDict):
    # Input
    research_question: str
    config: ResearchConfig

    # Planner output
    subtopics: List[str]
    search_queries: List[str]

    # Searcher output
    raw_papers: List[Paper]
    search_iterations: int          # đếm số lần retry

    # Memory check
    already_processed: List[str]    # paper IDs đã xử lý
    new_papers: List[Paper]         # chỉ papers chưa xử lý

    # Summarizer output
    summaries: List[PaperSummary]

    # Critic output
    contradictions: List[Contradiction]
    low_confidence_topics: List[str]  # topics cần tìm thêm
    critic_approved: bool
    critique_iterations: int

    # Writer output
    final_report: Optional[Report]

    # Metadata
    messages: Annotated[list, add_messages]  # conversation history
    error: Optional[str]
```

### Graph Nodes và Edges

```python
# src/graph/workflow.py
from langgraph.graph import StateGraph, END

def build_graph():
    graph = StateGraph(ResearchState)

    # Thêm nodes
    graph.add_node("planner",    planner_node)
    graph.add_node("searcher",   searcher_node)
    graph.add_node("memory",     memory_check_node)
    graph.add_node("summarizer", summarizer_node)
    graph.add_node("critic",     critic_node)
    graph.add_node("writer",     writer_node)

    # Edges tuyến tính
    graph.set_entry_point("planner")
    graph.add_edge("planner",    "searcher")
    graph.add_edge("searcher",   "memory")
    graph.add_edge("memory",     "summarizer")
    graph.add_edge("summarizer", "critic")

    # Conditional edges — đây là phần quan trọng nhất
    graph.add_conditional_edges(
        "critic",
        critic_routing,          # hàm quyết định đi đâu tiếp
        {
            "retry_search": "searcher",   # thiếu bằng chứng → tìm lại
            "approved":     "writer",     # đủ rồi → viết báo cáo
            "max_retry":    "writer",     # đã retry 3 lần → tiến tiếp
        }
    )
    graph.add_edge("writer", END)

    return graph.compile()
```

### Điều kiện routing của Critic

```python
# src/graph/conditions.py
def critic_routing(state: ResearchState) -> str:
    MAX_RETRIES = 3

    if state["critique_iterations"] >= MAX_RETRIES:
        return "max_retry"

    if state["low_confidence_topics"]:
        return "retry_search"       # còn topic chưa đủ evidence

    if state["critic_approved"]:
        return "approved"

    return "retry_search"
```

---

## Các lớp kiến trúc

### Layer 1 — UI Layer (Streamlit)

Hiển thị real-time:
- Live agent status panel (agent nào đang chạy)
- Paper list với relevance scores
- Contradiction dashboard
- Progress bar theo % hoàn thành
- Final report viewer + export PDF/Markdown

### Layer 2 — Orchestration Layer (LangGraph)

Quản lý toàn bộ luồng xử lý:
- State machine với conditional routing
- Retry logic (tối đa 3 vòng)
- Error handling và graceful degradation
- Checkpointing (có thể resume nếu crash)

### Layer 3 — Agent Layer

6 agents chuyên biệt, mỗi agent có system prompt và tool set riêng (xem [AGENTS.md](./AGENTS.md)).

### Layer 4 — Tool Layer

External tools agents gọi:
- `arxiv_search(query, max_results, year_from)` → List[Paper]
- `semantic_scholar_search(query)` → List[Paper]
- `load_pdf(url)` → str
- `web_search(query)` → List[SearchResult]

### Layer 5 — Storage Layer

- **Chroma DB**: lưu embeddings của papers đã xử lý, dùng cho Memory agent
- **SQLite**: lưu metadata (paper ID, title, authors, processed_at, session_id)
- **File system**: lưu generated reports theo session

### Layer 6 — Model Layer

Pluggable — có thể swap giữa:
- `gpt-4o` (mặc định, tốt nhất cho reasoning)
- `claude-3-5-sonnet` (alternative)
- `llama-3` qua Ollama (local, không tốn phí)

---

## Thiết kế quan trọng: tại sao Multi-Agent?

Câu hỏi hội đồng thường hỏi nhất. Lý do kỹ thuật:

| Vấn đề nếu dùng 1 LLM duy nhất | Giải pháp với Multi-Agent |
|----------------------------------|---------------------------|
| Context window quá lớn khi xử lý 20+ papers | Mỗi agent chỉ thấy phần context cần thiết |
| Khó enforce "chỉ tìm, không viết" hay "chỉ phê bình, không sửa" | Mỗi agent có system prompt và tools riêng |
| Không có cơ chế tự kiểm tra | Critic agent độc lập với Writer |
| Re-reading paper đã đọc | Memory agent track paper IDs trong vector DB |
| Không thể retry có chọn lọc | Conditional edges cho phép retry chỉ phần thiếu |
