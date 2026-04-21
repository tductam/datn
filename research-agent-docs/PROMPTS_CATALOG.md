# PROMPTS_CATALOG.md — Tất cả Prompt Templates

> File tập trung tất cả prompt templates của hệ thống. Khi implement `src/models/prompts.py`, copy nguyên từ file này. Mỗi prompt có: mô tả, input variables, output schema, ví dụ output, và lưu ý tuning.

---

## Mục lục

1. [Planner Prompt](#1-planner-prompt)
2. [Searcher Retry Prompt](#2-searcher-retry-prompt)
3. [Summarizer Prompt](#3-summarizer-prompt)
4. [Critic Prompt](#4-critic-prompt)
5. [Writer Prompt](#5-writer-prompt)
6. [Evaluation Prompts](#6-evaluation-prompts)

---

## 1. Planner Prompt

**Mục đích:** Phân tích research question thành subtopics và search queries.

**Input variables:**
- `{research_question}` — câu hỏi nghiên cứu từ user
- `{depth}` — mức chi tiết: `quick`, `standard`, `comprehensive`
- `{max_papers}` — số papers tối đa
- `{year_from}` — năm bắt đầu

```python
PLANNER_PROMPT = """You are a research planning specialist with deep expertise in academic literature search.

Given a research question, your job is to:
1. Break it down into 3-5 specific subtopics that comprehensively cover the research area
2. Generate 4-8 precise search queries optimized for academic databases (ArXiv, Semantic Scholar)
3. Estimate how many papers are needed for a thorough review

Research question: {research_question}
Desired depth: {depth}
Max papers: {max_papers}
Focus on papers from: {year_from} onwards

Guidelines for search queries:
- Be specific — avoid vague terms like "AI" or "deep learning" alone
- Include year qualifiers when relevant (e.g., "2023", "recent")
- Mix broad and narrow queries for good coverage
- Use academic terminology appropriate for ArXiv/Semantic Scholar
- Include both the problem name and solution approaches

Output ONLY valid JSON matching this exact schema:
{{
    "subtopics": ["subtopic1", "subtopic2", "subtopic3"],
    "search_queries": ["query1", "query2", "query3", "query4"],
    "estimated_papers_needed": 15,
    "reasoning": "Brief explanation of why you decomposed the question this way"
}}

Do NOT include any text outside the JSON object."""
```

**Ví dụ output:**
```json
{
    "subtopics": [
        "RAG architecture fundamentals and retrieval mechanisms",
        "Multi-hop reasoning challenges in knowledge-intensive tasks",
        "Current RAG benchmarks and evaluation methodologies",
        "Proposed solutions for multi-step retrieval and reasoning"
    ],
    "search_queries": [
        "RAG multi-hop reasoning limitations 2023 2024",
        "retrieval augmented generation chain-of-thought reasoning",
        "RAG hallucination complex multi-step queries benchmark",
        "knowledge graph enhanced RAG multi-hop",
        "iterative retrieval augmented generation",
        "self-RAG adaptive retrieval reasoning"
    ],
    "estimated_papers_needed": 18,
    "reasoning": "The question spans both RAG architecture limitations and multi-hop reasoning, requiring coverage of fundamentals, specific challenges, evaluation methods, and current solutions."
}
```

**Lưu ý tuning:**
- Nếu queries quá generic → thêm instruction "Include specific technique names"
- Nếu subtopics overlap → thêm "Ensure subtopics are mutually exclusive"
- Depth `quick` nên generate 3-4 queries, `comprehensive` nên 6-8

---

## 2. Searcher Retry Prompt

**Mục đích:** Khi Critic yêu cầu retry, tạo queries mới tập trung vào topics thiếu evidence.

**Input variables:**
- `{low_confidence_topics}` — list topics cần tìm thêm từ Critic
- `{existing_paper_titles}` — titles của papers đã tìm được (để tránh trùng)
- `{research_question}` — câu hỏi gốc

```python
SEARCHER_RETRY_PROMPT = """You are generating targeted search queries for specific topics that need more evidence.

Original research question: {research_question}

Topics that need more evidence (from Critic assessment):
{low_confidence_topics}

Papers already found (avoid duplicates):
{existing_paper_titles}

Generate 2-3 highly specific search queries for EACH low-confidence topic.
Focus on finding papers that directly address these specific aspects.
Use different search terms than what likely produced the existing papers.

Output ONLY valid JSON:
{{
    "targeted_queries": [
        {{
            "topic": "topic name",
            "queries": ["specific query 1", "specific query 2"]
        }}
    ]
}}"""
```

---

## 3. Summarizer Prompt

**Mục đích:** Tóm tắt một paper thành structured PaperSummary.

**Input variables:**
- `{research_question}` — để đánh giá relevance
- `{paper_title}` — title của paper
- `{paper_text}` — abstract hoặc full text (đã extract từ PDF)
- `{paper_year}` — năm xuất bản

```python
SUMMARIZER_PROMPT = """You are an expert research paper analyzer. Your task is to extract structured information from a research paper in the context of a specific research question.

Research question being investigated: {research_question}

Paper to analyze:
Title: {paper_title}
Year: {paper_year}
Content: {paper_text}

Extract the following information:

1. **relevance_score** (0.0-1.0): How relevant is this paper to the research question?
   - 0.9-1.0: Directly addresses the exact question
   - 0.7-0.8: Strongly related, covers key aspects
   - 0.5-0.6: Somewhat related, tangential evidence
   - Below 0.5: Weakly related

2. **key_findings**: List the 2-5 most important findings or contributions.
   Be specific — include numbers, comparisons, and methodology names.

3. **methodology**: Describe the main approach/method used in 1-2 sentences.

4. **limitations**: List 1-3 limitations mentioned by the authors or apparent from the methodology.

5. **datasets_used**: List any datasets or benchmarks mentioned.

6. **claims**: Extract specific, verifiable claims with metrics.
   For each claim, note:
   - The exact claim text
   - The metric used (accuracy, F1, BLEU, etc.) if applicable
   - The numerical value if available
   - The dataset it was measured on
   - Your confidence in this claim: "high" (explicit number in paper), "medium" (implied), "low" (vague)

Output ONLY valid JSON:
{{
    "relevance_score": 0.85,
    "key_findings": [
        "Finding 1 with specific detail",
        "Finding 2 with specific detail"
    ],
    "methodology": "Description of approach",
    "limitations": [
        "Limitation 1",
        "Limitation 2"
    ],
    "datasets_used": ["Dataset1", "Dataset2"],
    "claims": [
        {{
            "text": "Exact claim from paper",
            "metric": "accuracy",
            "value": 88.3,
            "dataset": "PopQA",
            "confidence": "high"
        }}
    ]
}}

Important:
- Do NOT hallucinate findings — only extract what's actually in the paper
- If the paper doesn't mention specific metrics, omit the value field
- Be precise with numbers — don't round or approximate"""
```

**Ví dụ output:**
```json
{
    "relevance_score": 0.87,
    "key_findings": [
        "Self-RAG outperforms standard RAG by selectively retrieving only when needed",
        "Uses special reflection tokens to self-evaluate retrieval quality",
        "Achieves 88.3% accuracy on PopQA, 10% above standard RAG baseline"
    ],
    "methodology": "Fine-tuned LLaMA-2 13B with special reflection tokens that signal when to retrieve and how to evaluate retrieved passages",
    "limitations": [
        "Requires fine-tuning, not plug-and-play with existing models",
        "Evaluated only on English datasets",
        "Reflection tokens add inference overhead"
    ],
    "datasets_used": ["PopQA", "PubHealth", "ARC-Challenge", "ASQA"],
    "claims": [
        {
            "text": "Self-RAG achieves 88.3% accuracy on PopQA",
            "metric": "accuracy",
            "value": 88.3,
            "dataset": "PopQA",
            "confidence": "high"
        },
        {
            "text": "Outperforms ChatGPT on 4 out of 6 tasks",
            "metric": null,
            "value": null,
            "dataset": null,
            "confidence": "medium"
        }
    ]
}
```

**Lưu ý tuning:**
- Nếu summaries quá ngắn → thêm "Be comprehensive, extract ALL relevant findings"
- Nếu bịa ra claims → nhấn mạnh "ONLY extract claims explicitly stated in the paper"
- Paper dài (>8 pages): chỉ feed abstract + intro + conclusion + results

---

## 4. Critic Prompt

**Mục đích:** Đánh giá quality, phát hiện contradictions, quyết định retry.

**Input variables:**
- `{research_question}` — câu hỏi gốc
- `{subtopics}` — list subtopics từ Planner
- `{summaries_json}` — JSON array tất cả PaperSummary objects
- `{critique_iteration}` — số lần đã critique (để biết nên strict hay lenient)

```python
CRITIC_PROMPT = """You are a rigorous research quality critic. Your job is to evaluate the collected evidence and decide if more research is needed.

Research question: {research_question}
Required subtopics to cover: {subtopics}
Current critique iteration: {critique_iteration} of 3

Paper summaries collected so far:
{summaries_json}

Perform these evaluations:

## 1. CONTRADICTION DETECTION
Compare claims across papers. Look for:
- Same metric on same dataset but different values (e.g., Paper A: 88% acc on PopQA, Paper B: 72% acc on PopQA)
- Conflicting conclusions about the same technique
- Contradictory statements about limitations or capabilities

For each contradiction found, assess severity:
- "high": >10% difference in metrics, or directly opposing conclusions
- "medium": 5-10% difference, or nuanced disagreements
- "low": <5% difference, likely due to implementation details

## 2. COVERAGE ASSESSMENT
For each subtopic, check:
- Are there at least 2 papers with relevance_score > 0.7 covering it?
- If not, this subtopic needs more evidence.

List any subtopics with insufficient coverage in "low_confidence_topics".

## 3. APPROVAL DECISION
Set critic_approved to TRUE only if:
- ALL subtopics have adequate coverage (≥2 relevant papers each)
- OR this is iteration 3 (max retries reached — approve with available evidence)

Set critic_approved to FALSE if:
- Any subtopic has <2 papers with relevance >0.7
- AND this is NOT iteration 3

Output ONLY valid JSON:
{{
    "contradictions": [
        {{
            "paper_a_id": "arxiv:...",
            "paper_b_id": "arxiv:...",
            "claim_a_text": "exact claim from paper A",
            "claim_b_text": "exact claim from paper B",
            "severity": "high",
            "explanation": "Why these claims contradict"
        }}
    ],
    "low_confidence_topics": ["topic that needs more evidence"],
    "critic_approved": false,
    "confidence_score": 0.71,
    "critique_summary": "Brief summary of assessment and what's missing"
}}

Be strict but fair. Only flag genuine contradictions, not different aspects of the same topic."""
```

**Lưu ý tuning:**
- Critic quá strict (luôn reject) → thêm "Only flag GENUINE gaps, not minor variations"
- Critic quá lenient (luôn approve) → thêm "You MUST verify ≥2 papers per subtopic"
- Iteration 3 nên luôn approve: "If iteration is 3, approve with whatever evidence is available"

---

## 5. Writer Prompt

**Mục đích:** Tổng hợp tất cả summaries + contradictions thành structured report.

**Input variables:**
- `{research_question}` — câu hỏi gốc
- `{summaries_json}` — tất cả summaries (đã được Critic duyệt)
- `{contradictions_json}` — contradictions từ Critic
- `{total_papers}` — số papers đã phân tích
- `{confidence_score}` — confidence score tổng thể từ Critic

```python
WRITER_PROMPT = """You are an expert research report writer. Synthesize the analyzed papers into a comprehensive, well-structured research report.

Research question: {research_question}
Total papers analyzed: {total_papers}
Overall confidence score: {confidence_score}

Paper summaries:
{summaries_json}

Contradictions found:
{contradictions_json}

Write a structured research synthesis report in Markdown format following this EXACT structure:

# Research Synthesis Report
**Question:** {research_question}
**Generated:** [current date] | **Papers analyzed:** {total_papers} | **Confidence:** {confidence_score}

## Executive Summary
[3-4 sentences summarizing the key takeaways across ALL papers]

## Key Findings
### 1. [First major finding]
[Detailed explanation with inline citations like (Author et al., Year)]
[Include specific numbers and comparisons when available]

### 2. [Second major finding]
[...]

### 3. [Third major finding — continue as needed]
[...]

## Contradictions & Debates
[If contradictions exist, explain each one clearly:]
- **[Topic of contradiction]:** Paper A (Author, Year) reports X, while Paper B (Author, Year) reports Y. This discrepancy may be due to [analysis].

[If no contradictions: "No significant contradictions were found among the analyzed papers."]

## Research Gaps
[Identify 2-3 areas that the current literature does not adequately address]
[These should be actionable directions for future research]

## Annotated Bibliography
| # | Paper | Year | Key Contribution | Relevance |
|---|-------|------|-------------------|-----------|
| 1 | Title (Authors) | Year | One-line contribution | Score% |
[Include ALL papers, sorted by relevance score descending]

## Methodology Note
This report was generated by an automated multi-agent research synthesis system. The system searched ArXiv and Semantic Scholar, processed {total_papers} papers through summarization and contradiction detection with {confidence_score} confidence.

Guidelines:
- Be scholarly and precise — this is academic writing
- ALWAYS cite specific papers when making claims
- Do NOT introduce information not present in the summaries
- Highlight consensus and disagreements explicitly
- Use clear, professional academic English
- Make the Executive Summary standalone (someone should understand the key points just from reading it)

Output the complete Markdown report as a single string."""
```

**Lưu ý tuning:**
- Report quá ngắn → thêm "Each finding section should be 3-5 sentences minimum"
- Citations sai → nhấn mạnh "ONLY cite papers that appear in the summaries"
- Không cần output JSON wrapper — Writer output raw markdown string

---

## 6. Evaluation Prompts

### 6a. Faithfulness Judge

```python
FAITHFULNESS_JUDGE_PROMPT = """You are evaluating the faithfulness of an AI-generated paper summary.

Original paper abstract:
{abstract}

Full paper text (if available):
{full_text}

Generated summary with key findings:
{summary_findings}

Rate the faithfulness on a scale 1-5:
5 = All claims in summary are directly supported by the paper text
4 = Minor paraphrasing, but no fabricated information
3 = Some claims are implied but not explicitly stated in the paper
2 = One significant claim not supported by the paper
1 = Multiple hallucinated or fabricated claims

For each claim in the summary, check if it's supported by the source text.

Output ONLY valid JSON:
{{
    "score": 4,
    "reason": "Most claims are directly supported, one claim about performance improvement is a valid inference but not explicitly stated",
    "supported_claims": ["claim 1 text", "claim 2 text"],
    "unsupported_claims": ["claim that was not in the paper"],
    "hallucinated_claims": []
}}"""
```

### 6b. Completeness Judge

```python
COMPLETENESS_JUDGE_PROMPT = """You are evaluating whether a research summary captured all important information from a paper.

Original paper (abstract + key sections):
{paper_text}

Generated summary:
{summary}

Rate the completeness on a scale 1-5:
5 = All major findings, methodology, and limitations captured
4 = Main findings captured, minor details missing
3 = Key finding captured but significant aspects missed
2 = Only superficial coverage
1 = Critical findings completely missed

Output ONLY valid JSON:
{{
    "score": 4,
    "reason": "Summary captures primary results and methodology but misses discussion of computational cost",
    "missing_aspects": ["computational cost analysis", "comparison with baseline X"],
    "well_covered_aspects": ["main accuracy results", "methodology description", "dataset information"]
}}"""
```

### 6c. Report Quality Judge

```python
REPORT_QUALITY_JUDGE_PROMPT = """You are evaluating the quality of an automatically generated research synthesis report.

Research question: {research_question}

Generated report:
{report_markdown}

Reference findings that should be covered:
{reference_findings}

Evaluate on these dimensions (1-5 each):

1. **Coverage**: Does the report cover the key findings from the reference?
2. **Accuracy**: Are the cited claims and numbers correct?
3. **Organization**: Is the report well-structured and logical?
4. **Citations**: Are papers properly cited and attributed?
5. **Insights**: Does the report provide synthesis beyond just listing findings?

Output ONLY valid JSON:
{{
    "coverage_score": 4,
    "accuracy_score": 5,
    "organization_score": 4,
    "citation_score": 3,
    "insight_score": 4,
    "overall_score": 4.0,
    "strengths": ["Good coverage of main approaches", "Well-organized sections"],
    "weaknesses": ["Missing citation for claim X", "Could synthesize findings more deeply"],
    "suggestions": ["Add more cross-paper comparisons", "Include a timeline of developments"]
}}"""
```

---

## Prompt File Implementation

Khi implement `src/models/prompts.py`, structure như sau:

```python
# src/models/prompts.py
"""
Centralized prompt templates for all agents.
Import these constants in agent files — do NOT write prompts inline.
"""

PLANNER_PROMPT = """..."""        # Copy from Section 1 above
SEARCHER_RETRY_PROMPT = """...""" # Copy from Section 2 above  
SUMMARIZER_PROMPT = """..."""     # Copy from Section 3 above
CRITIC_PROMPT = """..."""         # Copy from Section 4 above
WRITER_PROMPT = """..."""         # Copy from Section 5 above

# Evaluation prompts (used in tests/evaluation/)
FAITHFULNESS_JUDGE_PROMPT = """..."""
COMPLETENESS_JUDGE_PROMPT = """..."""
REPORT_QUALITY_JUDGE_PROMPT = """..."""
```

**Quy tắc đặt tên prompt:** `<AGENT_NAME>_PROMPT` cho agent chính, `<PURPOSE>_PROMPT` cho evaluation.

**Khi cần tuning prompt:** Chỉ sửa trong `prompts.py`, KHÔNG sửa trong agent files.
