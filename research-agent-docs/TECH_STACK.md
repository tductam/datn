# TECH_STACK.md — Công nghệ và lý do chọn

## Stack tổng quan

```
LangGraph          → Agent orchestration & state management
LangChain          → LLM abstractions, tool wrappers, prompt templates
OpenAI / Anthropic → LLM backbone (GPT-4o hoặc Claude 3.5 Sonnet)
Chroma DB          → Vector database (local, không cần cloud)
SQLite             → Metadata storage (paper info, session history)
Streamlit          → Web UI
ArXiv Python SDK   → Tìm kiếm papers từ ArXiv
Semantic Scholar API → Tìm kiếm papers có citation metrics
pypdf / pdfminer   → PDF text extraction
Pydantic           → Data validation & schemas
pytest             → Testing
```

---

## Chi tiết từng thành phần

### LangGraph — tại sao không dùng LangChain LCEL hay CrewAI?

**LangGraph** là lựa chọn tốt nhất cho đề tài này vì:

| Yêu cầu | LangGraph | LangChain LCEL | CrewAI |
|---------|-----------|----------------|--------|
| Conditional routing (Critic → retry) | ✓ native | Khó | Hạn chế |
| Shared state giữa agents | ✓ TypedDict state | Phức tạp | Riêng biệt |
| Vòng lặp có điều kiện | ✓ cycles trong graph | Không hỗ trợ | Có nhưng ít kiểm soát |
| Checkpointing / resume | ✓ built-in | Không | Không |
| Dễ debug từng bước | ✓ visual graph | Khó | Khó |
| Phù hợp cho capstone | ✓ concept rõ ràng | Abstraction cao | Ít tùy chỉnh |

LangGraph về bản chất là một **directed graph với shared state** — concept này dễ giải thích cho hội đồng và trực tiếp minh họa kiến trúc multi-agent.

```python
# Cài đặt
pip install langgraph langchain langchain-openai
```

---

### LLM Backend — GPT-4o vs Claude 3.5 Sonnet vs Local

**Khuyến nghị: GPT-4o làm mặc định, hỗ trợ Claude 3.5 Sonnet như alternative.**

| Model | Strengths | Weaknesses | Cost |
|-------|-----------|------------|------|
| GPT-4o | Reasoning tốt, JSON mode ổn định | Tốn phí | ~$0.005/1K tokens |
| Claude 3.5 Sonnet | Context window lớn (200K), tốt cho long docs | API key riêng | ~$0.003/1K tokens |
| Llama-3 (Ollama) | Miễn phí, local | Chậm hơn, reasoning kém hơn | Free |

**Implement pluggable:**
```python
# src/models/llm_factory.py
from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic

def get_llm(provider: str = "openai", model: str = None):
    if provider == "openai":
        return ChatOpenAI(
            model=model or "gpt-4o",
            temperature=0,          # 0 cho structured output
            response_format={"type": "json_object"}
        )
    elif provider == "anthropic":
        return ChatAnthropic(
            model=model or "claude-3-5-sonnet-20241022",
            temperature=0,
            max_tokens=4096
        )
    elif provider == "ollama":
        from langchain_ollama import ChatOllama
        return ChatOllama(model=model or "llama3.2")
```

---

### Chroma DB — Vector Database

**Tại sao Chroma thay vì Pinecone hay Weaviate?**

- Chroma chạy **local, không cần cloud account** → không phụ thuộc internet khi demo
- Persistent storage dễ setup, không cần Docker cho vector DB
- Python-native API, dễ tích hợp
- Đủ scale cho capstone (vài nghìn papers)

```python
# src/tools/vector_store.py
import chromadb
from chromadb.utils import embedding_functions

client = chromadb.PersistentClient(path="./data/chroma")
embed_fn = embedding_functions.OpenAIEmbeddingFunction(
    api_key=os.environ["OPENAI_API_KEY"],
    model_name="text-embedding-3-small"    # rẻ hơn large, đủ dùng
)

collection = client.get_or_create_collection(
    name="research_papers",
    embedding_function=embed_fn,
    metadata={"hnsw:space": "cosine"}
)

def embed_and_store(paper_id: str, text: str, metadata: dict):
    collection.add(
        documents=[text],
        metadatas=[metadata],
        ids=[paper_id]
    )

def similarity_search(query: str, n_results: int = 5):
    return collection.query(
        query_texts=[query],
        n_results=n_results
    )
```

---

### ArXiv API

```python
# src/tools/arxiv_tool.py
import arxiv

def search_arxiv(query: str, max_results: int = 10, year_from: int = 2020):
    client = arxiv.Client()
    search = arxiv.Search(
        query=query,
        max_results=max_results * 2,    # lấy dư, filter sau
        sort_by=arxiv.SortCriterion.Relevance
    )

    papers = []
    for result in client.results(search):
        if result.published.year >= year_from:
            papers.append({
                "id": result.entry_id,
                "title": result.title,
                "authors": [a.name for a in result.authors],
                "abstract": result.summary,
                "pdf_url": result.pdf_url,
                "published": result.published.isoformat(),
                "categories": result.categories,
                "source": "arxiv"
            })

    return papers[:max_results]
```

---

### Semantic Scholar API

Ưu điểm so với ArXiv: có **citation count** và **influence metrics** — useful cho relevance scoring.

```python
# src/tools/semantic_scholar.py
import requests

BASE_URL = "https://api.semanticscholar.org/graph/v1"

def search_papers(query: str, limit: int = 10, fields: list = None):
    fields = fields or [
        "title", "authors", "year", "abstract",
        "citationCount", "influentialCitationCount",
        "openAccessPdf", "externalIds"
    ]

    resp = requests.get(
        f"{BASE_URL}/paper/search",
        params={
            "query": query,
            "limit": limit,
            "fields": ",".join(fields)
        },
        headers={"x-api-key": os.environ.get("S2_API_KEY", "")}
    )
    resp.raise_for_status()
    return resp.json().get("data", [])
```

**Lưu ý:** Semantic Scholar API miễn phí nhưng rate limit 100 req/5 min. Có thể đăng ký API key để tăng lên 1 req/second.

---

### Streamlit UI

**Cấu trúc dashboard:**
```python
# src/ui/app.py — skeleton
import streamlit as st
from src.graph.workflow import build_graph

st.set_page_config(layout="wide", page_title="Research Agent")

# Sidebar: config
with st.sidebar:
    st.title("Research Config")
    question = st.text_area("Research question", height=100)
    depth = st.select_slider("Depth", ["quick", "standard", "comprehensive"])
    max_papers = st.slider("Max papers", 5, 30, 15)
    year_from = st.number_input("Papers from year", 2018, 2025, 2022)
    run_btn = st.button("Run Research", type="primary")

# Main: 3 columns
col1, col2 = st.columns([1, 2])

with col1:
    st.subheader("Agent Status")
    agent_status = st.empty()   # update real-time

    st.subheader("Statistics")
    stats_container = st.empty()

with col2:
    st.subheader("Papers Found")
    papers_container = st.empty()

    st.subheader("Contradictions")
    contradiction_container = st.empty()

# Bottom: final report
st.subheader("Research Report")
report_container = st.empty()

# Chạy graph khi bấm nút
if run_btn and question:
    graph = build_graph()
    config = {"research_question": question, "depth": depth, ...}

    # Stream updates
    for event in graph.stream(config):
        # Update UI theo từng event
        update_ui(event, agent_status, papers_container, ...)
```

---

### Requirements.txt

```txt
# Core
langgraph>=0.2.0
langchain>=0.3.0
langchain-openai>=0.2.0
langchain-anthropic>=0.2.0
langchain-community>=0.3.0

# LLM providers (chọn 1 hoặc cả 2)
openai>=1.50.0
anthropic>=0.36.0

# Vector DB
chromadb>=0.5.0

# Academic APIs
arxiv>=2.1.0
requests>=2.31.0          # Semantic Scholar

# PDF processing
pypdf>=4.0.0
pdfminer.six>=20221105

# UI
streamlit>=1.38.0

# Data
pydantic>=2.0.0
sqlalchemy>=2.0.0         # SQLite ORM

# Evaluation
rouge-score>=0.1.2
bert-score>=0.3.13

# Dev
pytest>=8.0.0
pytest-asyncio>=0.23.0
python-dotenv>=1.0.0
```

---

### .env.example

```bash
# LLM Provider (chọn 1)
OPENAI_API_KEY=sk-...
ANTHROPIC_API_KEY=sk-ant-...
LLM_PROVIDER=openai              # openai | anthropic | ollama
LLM_MODEL=gpt-4o                 # tên model cụ thể

# Academic APIs
SEMANTIC_SCHOLAR_API_KEY=        # optional, tăng rate limit

# Storage
CHROMA_PATH=./data/chroma
SQLITE_PATH=./data/metadata.db

# Agent config
MAX_CRITIQUE_ITERATIONS=3
MAX_PAPERS_PER_SEARCH=10
MIN_RELEVANCE_THRESHOLD=0.6

# UI
STREAMLIT_PORT=8501
```
