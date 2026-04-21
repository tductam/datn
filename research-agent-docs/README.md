# Multi-Agent Research Synthesis System

> **Tên tiếng Việt:** Thiết kế và triển khai hệ thống đa tác tử tổng hợp tri thức khoa học sử dụng Retrieval-Augmented Generation
>
> **Tên tiếng Anh:** Design and Implementation of a Multi-Agent System for Automated Scientific Research Synthesis

Capstone / Final Year Project — AI Engineering track, 2025–2026.

---

## Tổng quan

Hệ thống nhận một **câu hỏi nghiên cứu** từ người dùng, tự động tìm kiếm tài liệu khoa học từ ArXiv và Semantic Scholar, tóm tắt, phát hiện mâu thuẫn giữa các nguồn, và tổng hợp thành một **báo cáo cấu trúc** có trích dẫn đầy đủ.

Điểm khác biệt so với công cụ tìm kiếm thông thường:
- Nhiều agents phối hợp **phi tuyến tính** — Critic agent có thể yêu cầu Searcher tìm lại nếu thiếu bằng chứng.
- **Memory xuyên suốt session** — hệ thống nhớ paper nào đã đọc, tránh xử lý lại.
- **Self-correction loop** — Critic tự đánh giá độ tin cậy và re-rank findings.
- **Contradiction detection** — phát hiện khi hai paper đưa ra kết luận trái chiều trên cùng dataset.

---

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Agent Orchestration | LangGraph ≥0.2.0 |
| LLM Abstractions | LangChain ≥0.3.0 |
| LLM Backbone | OpenAI GPT-4o / Claude 3.5 Sonnet / Llama-3 (Ollama) |
| Vector Database | ChromaDB ≥0.5.0 |
| Data Validation | Pydantic v2 |
| Web UI | Streamlit ≥1.38.0 |
| Testing | pytest + pytest-asyncio |
| Language | Python ≥3.11 |

---

## Cấu trúc thư mục dự án

```
research-agent/
├── CLAUDE.md                  # AI coding master instructions
├── .cursorrules               # Cursor AI rules
├── .env.example               # Template API keys
├── requirements.txt
├── docker-compose.yml
│
├── src/
│   ├── config.py              # Centralized configuration
│   ├── agents/                # 1 file per agent
│   │   ├── planner.py         # Phân tích câu hỏi → search plan
│   │   ├── searcher.py        # Tìm papers từ ArXiv/S2
│   │   ├── memory.py          # Check papers đã xử lý
│   │   ├── summarizer.py      # Tóm tắt papers
│   │   ├── critic.py          # Đánh giá + contradiction detection
│   │   └── writer.py          # Tổng hợp báo cáo
│   ├── graph/                 # LangGraph wiring
│   │   ├── state.py           # ResearchState TypedDict
│   │   ├── workflow.py        # Graph nodes + edges
│   │   └── conditions.py      # Conditional routing logic
│   ├── tools/                 # External API wrappers
│   │   ├── arxiv_tool.py
│   │   ├── semantic_scholar.py
│   │   ├── pdf_loader.py
│   │   └── vector_store.py
│   ├── models/                # Data models (no logic)
│   │   ├── schemas.py         # Pydantic models
│   │   ├── prompts.py         # Prompt templates
│   │   └── llm_factory.py     # LLM provider factory
│   └── ui/
│       └── app.py             # Streamlit dashboard
│
├── tests/
│   ├── conftest.py            # Shared fixtures
│   ├── test_agents/           # Unit tests (mock LLM)
│   ├── test_tools/            # Integration tests (real API)
│   ├── test_graph/            # Graph structure tests
│   ├── test_models/           # Schema validation tests
│   └── evaluation/            # Benchmark suite
│
├── data/                      # Runtime data (gitignored)
│   ├── chroma/
│   └── metadata.db
│
└── docs/
    ├── research-agent-docs/   # Bộ tài liệu này
    └── report/                # Báo cáo đồ án
```

---

## Quick Start

```bash
# 1. Clone và cài đặt
git clone https://github.com/your-username/research-agent.git
cd research-agent
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt

# 2. Cấu hình API keys
cp .env.example .env
# Điền OPENAI_API_KEY hoặc ANTHROPIC_API_KEY vào .env

# 3. Khởi động vector DB
docker-compose up -d chromadb

# 4. Chạy Streamlit UI
streamlit run src/ui/app.py
```

---

## Ví dụ sử dụng

**Input:**
```
Research question: "What are the current limitations of RAG systems in multi-hop reasoning?"
Depth: comprehensive
Max papers: 20
Year range: 2022–2025
```

**Output:**
- Structured report (Markdown + PDF export)
- Paper list với relevance scores
- Contradiction report (nếu có)
- Annotated bibliography

---

## Tài liệu

### 📖 Bắt đầu từ đây
| File | Nội dung | Đọc khi |
|------|---------|---------|
| [CLAUDE.md](./CLAUDE.md) | Master AI coding instructions | **Đọc đầu tiên** — trước khi viết code |
| [IMPLEMENTATION_GUIDE.md](./IMPLEMENTATION_GUIDE.md) | Hướng dẫn implement từng file | Bắt đầu coding |

### 🏗️ Kiến trúc & Thiết kế
| File | Nội dung |
|------|---------|
| [ARCHITECTURE.md](./ARCHITECTURE.md) | Kiến trúc tổng quan, LangGraph state machine |
| [AGENTS.md](./AGENTS.md) | Mô tả chi tiết 6 agents (prompts, tools, I/O) |
| [DATA_FLOW.md](./DATA_FLOW.md) | Pydantic schemas, state transitions end-to-end |
| [TECH_STACK.md](./TECH_STACK.md) | Lý do chọn công nghệ, code snippets |

### 🔧 Coding Patterns & Rules
| File | Nội dung |
|------|---------|
| [AI_CODING_CONTEXT.md](./AI_CODING_CONTEXT.md) | Coding rules, patterns, anti-patterns |
| [.cursorrules](./.cursorrules) | Compact rules cho Cursor AI |
| [PROMPTS_CATALOG.md](./PROMPTS_CATALOG.md) | Tất cả prompt templates với examples |
| [ERROR_HANDLING.md](./ERROR_HANDLING.md) | Error scenarios, fallback strategies |

### 🧪 Testing & Evaluation
| File | Nội dung |
|------|---------|
| [TESTING_GUIDE.md](./TESTING_GUIDE.md) | Test patterns, fixtures, pytest config |
| [EVALUATION.md](./EVALUATION.md) | Metrics, benchmarks, LLM-as-judge |

### 📋 Planning
| File | Nội dung |
|------|---------|
| [ROADMAP.md](./ROADMAP.md) | Sprint plan, milestones, câu hỏi hội đồng |
| [GLOSSARY.md](./GLOSSARY.md) | Thuật ngữ domain |

---

## Cách dùng với AI Coding Tools

### Claude Code
Mở project folder → Claude tự đọc `CLAUDE.md`. Bắt đầu bằng:
> "Đọc CLAUDE.md, sau đó implement [module cần viết]"

### Cursor
Mở project folder → Cursor tự đọc `.cursorrules`. Khi cần context sâu hơn:
> "@AI_CODING_CONTEXT.md implement [module]"

### GitHub Copilot
Comment đầu file referencing docs:
```python
# See AGENTS.md for Planner agent specification
# See PROMPTS_CATALOG.md for prompt template
```

---

## License

MIT License — xem file LICENSE.
