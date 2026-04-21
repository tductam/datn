# ROADMAP.md — Kế hoạch triển khai

## Tổng quan timeline

```
Tuần 1–2   │ Sprint 1: Foundation & Tools
Tuần 3–4   │ Sprint 2: Core Agents (Planner + Searcher + Memory)
Tuần 5–6   │ Sprint 3: Summarizer + Critic + self-correction loop
Tuần 7–8   │ Sprint 4: Writer + Streamlit UI
Tuần 9–10  │ Sprint 5: Evaluation + benchmarking
Tuần 11–12 │ Sprint 6: Polish + báo cáo đồ án
```

---

## Sprint 1 — Foundation & Tools (tuần 1–2)

**Mục tiêu:** Setup project, implement và test từng tool riêng lẻ, chưa có agents hay LangGraph.

**Tasks:**

- [ ] Setup repo, virtual env, `.env`, `requirements.txt`
- [ ] Implement `arxiv_tool.py` — search + parse kết quả
- [ ] Implement `semantic_scholar.py` — search + rate limiting
- [ ] Implement `pdf_loader.py` — download và extract text từ PDF
- [ ] Implement `vector_store.py` — Chroma setup, embed, query, get_existing_ids
- [ ] Implement `schemas.py` — tất cả Pydantic models
- [ ] Viết unit tests cho từng tool
- [ ] Setup SQLite schema cho metadata

**Deliverable:** Có thể chạy `python test_tools.py` và thấy papers được tìm + lưu vào Chroma thành công.

**Rủi ro sprint này:**
- ArXiv API có thể rate limit → implement retry với exponential backoff
- PDF extract thất bại với một số paper → fallback về abstract only

---

## Sprint 2 — Core Agents: Planner + Searcher + Memory (tuần 3–4)

**Mục tiêu:** Implement 3 agent đầu tiên + LangGraph state, chạy được partial pipeline.

**Tasks:**

- [ ] Implement `state.py` — `ResearchState` TypedDict đầy đủ
- [ ] Implement `planner.py` — prompt + structured output parsing
- [ ] Implement `searcher.py` — gọi tools, dedup, retry logic
- [ ] Implement `memory.py` — check Chroma, tách new vs cached
- [ ] Implement `workflow.py` — graph với 3 nodes đầu (Planner → Searcher → Memory)
- [ ] Test partial pipeline end-to-end
- [ ] Implement `prompts.py` — tách prompt templates ra file riêng

**Deliverable:** Nhập research question → nhận được list papers đã qua Memory check, chia thành new/cached.

**Prompt template Planner (ví dụ):**
```python
PLANNER_PROMPT = """You are a research planning specialist.

Research question: {research_question}
Desired depth: {depth}
Max papers: {max_papers}
Focus on papers from: {year_from} onwards

Break this question into subtopics and generate search queries.

Output ONLY valid JSON:
{{
  "subtopics": ["subtopic1", "subtopic2", ...],
  "search_queries": ["query1", "query2", ...],
  "reasoning": "brief explanation of decomposition"
}}
"""
```

---

## Sprint 3 — Summarizer + Critic + Self-Correction (tuần 5–6)

**Mục tiêu:** Implement phần phức tạp nhất — Summarizer, Critic, và conditional routing.

**Tasks:**

- [ ] Implement `summarizer.py` — full paper reading logic + PaperSummary output
- [ ] Implement `critic.py` — contradiction detection + coverage assessment
- [ ] Implement `conditions.py` — `critic_routing()` function
- [ ] Thêm conditional edges vào `workflow.py`
- [ ] Test self-correction loop: đảm bảo retry đúng cách, không vô hạn
- [ ] Implement relevance scoring trong Summarizer
- [ ] Test contradiction detection với cặp papers đã biết có mâu thuẫn

**Deliverable:** Pipeline chạy full từ question → summaries → Critic → (retry nếu cần) → approved. Chưa có Writer.

**Điểm dễ sai:** Critic prompt cần rất cụ thể về khi nào `critic_approved = True`. Nếu prompt mơ hồ, Critic luôn approve hoặc luôn reject.

```python
CRITIC_PROMPT = """You are a research quality critic.

Research question: {research_question}
Required subtopics: {subtopics}

Paper summaries provided:
{summaries_json}

Your tasks:
1. For each subtopic, check if there are at least 2 papers with relevance_score > 0.7
2. Identify any claims that contradict each other (same metric, different values, same dataset)
3. Decide if more search is needed

Output ONLY valid JSON:
{{
  "contradictions": [...],
  "low_confidence_topics": [...],  // subtopics with < 2 high-relevance papers
  "critic_approved": true/false,   // true ONLY if low_confidence_topics is empty
  "confidence_score": 0.0-1.0,
  "critique_summary": "..."
}}
"""
```

---

## Sprint 4 — Writer + Streamlit UI (tuần 7–8)

**Mục tiêu:** Hoàn thiện pipeline với Writer agent và xây dựng Streamlit dashboard.

**Tasks:**

- [ ] Implement `writer.py` — tổng hợp thành structured report
- [ ] Hoàn thiện `workflow.py` — full graph từ start đến END
- [ ] Implement `app.py` — Streamlit UI cơ bản
- [ ] Live agent status updates trong UI (dùng `st.empty()` + streaming)
- [ ] Paper list display với relevance score badges
- [ ] Contradiction panel
- [ ] Report viewer + export Markdown/PDF
- [ ] Error handling và loading states trong UI

**Deliverable:** Demo-ready. Có thể chạy full demo cho người ngoài xem.

**UI priorities theo thứ tự:**
1. Live agent status (phải có — đây là phần "wow" của demo)
2. Final report display
3. Paper list với scores
4. Contradiction panel
5. Export options (nice-to-have)

---

## Sprint 5 — Evaluation & Benchmarking (tuần 9–10)

**Mục tiêu:** Đo chất lượng hệ thống với số liệu cụ thể (xem [EVALUATION.md](./EVALUATION.md)).

**Tasks:**

- [ ] Tạo `benchmark_questions.json` — 25 câu hỏi với ground truth
- [ ] Tạo `contradiction_benchmark.json` — 15 cặp papers
- [ ] Implement `eval_runner.py`
- [ ] Chạy evaluation, ghi lại results
- [ ] So sánh with/without self-correction
- [ ] Phân tích error cases — hệ thống sai ở đâu và tại sao?
- [ ] Viết phần Experiments trong báo cáo

**Deliverable:** `evaluation_results.json` với đầy đủ metrics. Biết được điểm mạnh và yếu cụ thể của hệ thống.

---

## Sprint 6 — Polish & Báo cáo (tuần 11–12)

**Mục tiêu:** Hoàn thiện sản phẩm và viết báo cáo đồ án.

**Tasks:**

- [ ] Fix bugs từ evaluation
- [ ] Cải thiện prompts dựa trên error analysis
- [ ] Tối ưu performance (caching, parallel calls)
- [ ] Viết README cuối cùng
- [ ] Hoàn thiện báo cáo đồ án:
  - Introduction & Motivation
  - Related Work (RAG, Multi-Agent Systems, LangGraph)
  - System Design & Architecture
  - Implementation Details
  - Experiments & Evaluation
  - Discussion & Future Work
  - Conclusion
- [ ] Chuẩn bị slides bảo vệ
- [ ] Rehearsal demo 2–3 lần

---

## Câu hỏi hội đồng dự đoán — và cách trả lời

| Câu hỏi | Cách trả lời |
|---------|-------------|
| Tại sao cần multi-agent, 1 LLM không được sao? | Phân quyền rõ ràng, tránh context contamination, kiến trúc dễ mở rộng — xem ARCHITECTURE.md |
| Hệ thống đúng hay sai, đo bằng gì? | Evaluation framework 3 levels — xem EVALUATION.md, đặc biệt recall@K và LLM-as-judge |
| Self-correction có thực sự cải thiện không? | Có số liệu: so sánh with/without correction, improvement ≥ X% |
| Critic phát hiện contradiction thế nào? | Detect by matching metric + dataset + conflicting values, precision/recall đo được |
| LangGraph là gì, tại sao chọn? | State machine với conditional routing, hỗ trợ cycles — giải thích graph diagram |
| Hướng phát triển tiếp theo? | Domain-specific (y tế, luật), human-in-the-loop review, export sang Notion/Google Scholar |

---

## Definition of Done

Đề tài hoàn thành khi:

- [ ] Toàn bộ 6 agents hoạt động đúng
- [ ] Streamlit UI chạy được, có live agent status
- [ ] Evaluation results đạt target (Recall@10 ≥ 0.70, Faithfulness ≥ 4.0, v.v.)
- [ ] Báo cáo đồ án hoàn chỉnh (≥ 50 trang)
- [ ] Demo chạy ổn định với 3 test cases khác nhau
- [ ] Code có unit tests với coverage ≥ 60%
- [ ] README đủ để người khác setup và chạy được
