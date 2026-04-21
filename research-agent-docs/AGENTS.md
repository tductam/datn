# AGENTS.md — Mô tả chi tiết từng Agent

Mỗi agent được định nghĩa bởi 4 thứ: **vai trò**, **tools được phép dùng**, **system prompt**, và **output schema**. Agents không chia sẻ tools tùy tiện — đây là thiết kế có chủ đích để tránh side effects.

---

## 1. Planner Agent

**Vai trò:** Nhận câu hỏi nghiên cứu thô từ user, phân tích và tạo ra kế hoạch tìm kiếm có cấu trúc.

**Tools:** Không có tool ngoài — chỉ dùng LLM reasoning thuần túy.

**Input:**
```python
{
    "research_question": "What are the limitations of RAG in multi-hop reasoning?",
    "depth": "comprehensive",       # quick / standard / comprehensive
    "year_from": 2022,
    "max_papers": 20
}
```

**Output:**
```python
{
    "subtopics": [
        "RAG architecture fundamentals",
        "Multi-hop reasoning challenges",
        "Current RAG benchmarks",
        "Proposed solutions and limitations"
    ],
    "search_queries": [
        "RAG multi-hop reasoning limitations 2023",
        "retrieval augmented generation chain reasoning",
        "RAG hallucination complex queries benchmark",
        "knowledge graph RAG multi-step"
    ],
    "estimated_papers_needed": 15
}
```

**System prompt:**
```
You are a research planning specialist. Given a research question, your job is to:
1. Break it down into 3-5 specific subtopics
2. Generate 4-8 precise search queries optimized for academic databases
3. Estimate how many papers are needed for a comprehensive review

Output ONLY valid JSON matching the schema. Do not write prose.
Be specific in queries — avoid vague terms. Include years when relevant.
```

---

## 2. Searcher Agent

**Vai trò:** Thực thi các search queries, thu thập papers từ academic APIs.

**Tools được phép:**
- `arxiv_search(query: str, max_results: int, year_from: int) → List[Paper]`
- `semantic_scholar_search(query: str, fields: List[str]) → List[Paper]`
- `web_search(query: str) → List[SearchResult]` (fallback)

**KHÔNG được phép:** summarize, write, critique — chỉ search và collect.

**Input:** `search_queries` từ Planner + context về `low_confidence_topics` từ Critic (nếu đây là retry).

**Output:**
```python
{
    "raw_papers": [
        {
            "id": "arxiv:2310.11511",
            "title": "Self-RAG: Learning to Retrieve...",
            "authors": ["Asai et al."],
            "year": 2023,
            "abstract": "...",
            "pdf_url": "https://arxiv.org/pdf/2310.11511",
            "source": "arxiv",
            "relevance_score": null    # chưa tính ở bước này
        }
    ],
    "search_metadata": {
        "queries_executed": 6,
        "total_found": 47,
        "after_dedup": 23
    }
}
```

**Logic quan trọng:**
- Deduplication bằng paper ID trước khi trả về
- Nếu là retry: chỉ search theo `low_confidence_topics`, không search lại toàn bộ
- Rate limiting: 1 request/second với ArXiv API

```python
# src/agents/searcher.py — cấu trúc cơ bản
async def searcher_node(state: ResearchState) -> ResearchState:
    queries = state["search_queries"]

    # Nếu là retry, chỉ dùng queries cho topics thiếu
    if state["low_confidence_topics"]:
        queries = generate_targeted_queries(state["low_confidence_topics"])

    papers = []
    for query in queries:
        results = await arxiv_tool.search(query, max_results=5)
        papers.extend(results)

    # Dedup by ID
    seen_ids = set()
    unique_papers = []
    for p in papers:
        if p.id not in seen_ids:
            seen_ids.add(p.id)
            unique_papers.append(p)

    return {**state, "raw_papers": unique_papers}
```

---

## 3. Memory Agent

**Vai trò:** Kiểm tra papers nào đã được xử lý trong các sessions trước. Tránh re-embedding và re-summarizing cùng một paper.

**Tools được phép:**
- `vector_store.search_by_id(paper_id: str) → Optional[PaperSummary]`
- `vector_store.get_existing_ids(ids: List[str]) → List[str]`

**Logic:**
```python
async def memory_check_node(state: ResearchState) -> ResearchState:
    raw_papers = state["raw_papers"]
    paper_ids = [p.id for p in raw_papers]

    # Query Chroma để tìm IDs đã có
    existing_ids = await vector_store.get_existing_ids(paper_ids)

    new_papers = [p for p in raw_papers if p.id not in existing_ids]
    already_processed = [p for p in raw_papers if p.id in existing_ids]

    # Lấy summaries cũ từ DB cho papers đã xử lý
    cached_summaries = []
    for pid in existing_ids:
        summary = await vector_store.get_summary(pid)
        if summary:
            cached_summaries.append(summary)

    return {
        **state,
        "new_papers": new_papers,
        "already_processed": [p.id for p in already_processed],
        "summaries": cached_summaries    # pre-load từ cache
    }
```

**Tại sao cần agent riêng cho việc này?** Vì Memory check cần xảy ra TRƯỚC Summarizer — nếu gộp vào Summarizer thì logic phức tạp hơn và khó test riêng lẻ.

---

## 4. Summarizer Agent

**Vai trò:** Đọc từng paper (abstract + full text nếu cần), trích xuất thông tin có cấu trúc.

**Tools được phép:**
- `pdf_loader.load(url: str) → str`
- `vector_store.embed_and_store(paper: Paper, summary: PaperSummary)`

**KHÔNG được phép:** search, critique, write final report.

**Output cho mỗi paper:**
```python
{
    "paper_id": "arxiv:2310.11511",
    "title": "Self-RAG: Learning to Retrieve...",
    "relevance_score": 0.87,        # 0–1, so sánh với research question
    "key_findings": [
        "Self-RAG outperforms standard RAG on multi-hop benchmarks",
        "Retrieval is selective, not always triggered",
    ],
    "methodology": "Fine-tuned LLaMA-2 with special reflection tokens",
    "limitations": [
        "Requires fine-tuning, not plug-and-play",
        "Evaluated only on English datasets"
    ],
    "datasets_used": ["PopQA", "PubHealth", "ARC-Challenge"],
    "claims": [
        {
            "claim": "Achieves 88.3% accuracy on PopQA",
            "confidence": "high",    # dựa trên presence of numbers/tables
            "verifiable": true
        }
    ]
}
```

**Chiến lược đọc paper:**
- Nếu paper < 8 pages: đọc full text
- Nếu paper > 8 pages: đọc abstract + introduction + conclusion + results section
- Luôn extract bảng kết quả nếu có

---

## 5. Critic Agent ⭐ (Agent quan trọng nhất)

**Vai trò:** Đánh giá toàn bộ summaries, phát hiện mâu thuẫn, quyết định có cần tìm thêm không.

**Tools được phép:** Chỉ đọc state, không gọi external tools.

**KHÔNG được phép:** search, summarize, viết report.

**Hai nhiệm vụ chính:**

### 5a. Contradiction Detection

```python
# Tìm các cặp papers có claims mâu thuẫn nhau
def detect_contradictions(summaries: List[PaperSummary]) -> List[Contradiction]:
    contradictions = []
    for i, s1 in enumerate(summaries):
        for j, s2 in enumerate(summaries[i+1:], i+1):
            # So sánh claims trên cùng dataset/metric
            for c1 in s1.claims:
                for c2 in s2.claims:
                    if same_metric(c1, c2) and values_conflict(c1, c2):
                        contradictions.append(Contradiction(
                            paper_a=s1.paper_id,
                            paper_b=s2.paper_id,
                            claim_a=c1,
                            claim_b=c2,
                            severity="high" if abs_diff(c1, c2) > 0.1 else "low"
                        ))
    return contradictions
```

### 5b. Coverage Assessment

```python
def assess_coverage(
    subtopics: List[str],
    summaries: List[PaperSummary]
) -> List[str]:
    """
    Trả về list subtopics chưa có đủ evidence.
    Nếu một subtopic chỉ có < 2 papers với relevance > 0.7 → cần tìm thêm.
    """
    low_confidence = []
    for topic in subtopics:
        relevant = [s for s in summaries
                    if topic_matches(topic, s) and s.relevance_score > 0.7]
        if len(relevant) < 2:
            low_confidence.append(topic)
    return low_confidence
```

**Output:**
```python
{
    "contradictions": [...],
    "low_confidence_topics": ["Multi-hop reasoning solutions"],  # cần retry
    "critic_approved": False,
    "critique_summary": "Found 2 contradictions on accuracy metrics. Topic 'solutions' underrepresented.",
    "confidence_score": 0.71    # overall confidence 0–1
}
```

**Routing logic:**
- `low_confidence_topics` không rỗng AND `critique_iterations < 3` → retry Searcher
- `low_confidence_topics` rỗng hoặc đã retry 3 lần → approve → Writer

---

## 6. Writer Agent

**Vai trò:** Tổng hợp tất cả summaries và critique thành báo cáo cuối cùng.

**Tools được phép:** Chỉ đọc state.

**KHÔNG được phép:** search, critique, modify summaries.

**Output format:**
```markdown
# Research Synthesis Report
**Question:** What are the limitations of RAG in multi-hop reasoning?
**Generated:** 2025-01-15 | **Papers analyzed:** 14 | **Confidence:** 0.82

## Executive Summary
[3-4 câu tóm tắt toàn bộ findings]

## Key Findings
### 1. [Finding 1]
[Giải thích + citations]

### 2. [Finding 2]
...

## Contradictions & Debates
[Nếu có contradictions từ Critic]

## Research Gaps
[Topics mà literature chưa giải quyết được]

## Annotated Bibliography
| Paper | Year | Key Contribution | Relevance |
|-------|------|-----------------|-----------|
| ...   | ...  | ...             | 87%       |

## Methodology Note
[Mô tả cách hệ thống tìm và xử lý papers]
```

---

## Tóm tắt phân quyền agents

| Agent | Search | Read Papers | Summarize | Critique | Write Report |
|-------|--------|-------------|-----------|----------|--------------|
| Planner | | | | | |
| Searcher | ✓ | | | | |
| Memory | | ✓ (DB) | | | |
| Summarizer | | ✓ | ✓ | | |
| Critic | | ✓ (summaries) | | ✓ | |
| Writer | | ✓ (summaries) | | | ✓ |

Phân quyền rõ ràng này là lý do kỹ thuật chính biện hộ cho kiến trúc multi-agent.
