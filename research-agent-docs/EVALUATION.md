# EVALUATION.md — Framework Đánh Giá Chất Lượng Hệ Thống

Đây là phần phân biệt capstone tốt và capstone xuất sắc. Hội đồng **chắc chắn** hỏi: "Làm sao biết hệ thống hoạt động tốt?" — cần có câu trả lời cụ thể với số liệu.

---

## Tổng quan evaluation framework

Hệ thống được đánh giá ở **3 cấp độ**:

```
Level 1: Component-level  → từng agent đúng không?
Level 2: System-level     → pipeline tổng thể tốt không?
Level 3: User-level       → người dùng thực có hài lòng không?
```

---

## Level 1: Component Evaluation

### 1a. Searcher Agent — Retrieval Quality

**Metric:** Recall@K — trong K papers tìm được, bao nhiêu % là relevant?

**Cách đo:**
```python
# tests/evaluation/eval_searcher.py
BENCHMARK_QUERIES = [
    {
        "query": "RAG multi-hop reasoning limitations",
        "relevant_paper_ids": [   # ground truth — lấy từ survey papers có sẵn
            "arxiv:2310.11511",   # Self-RAG
            "arxiv:2305.14314",   # FLARE
            "arxiv:2212.10560",   # IRCoT
        ]
    },
    # ... 20 queries nữa
]

def evaluate_searcher(benchmark: list, k: int = 10) -> dict:
    recalls = []
    for item in benchmark:
        retrieved = searcher.search(item["query"], max_results=k)
        retrieved_ids = {p.id for p in retrieved}
        relevant_ids = set(item["relevant_paper_ids"])

        recall = len(retrieved_ids & relevant_ids) / len(relevant_ids)
        recalls.append(recall)

    return {
        "recall_at_k": sum(recalls) / len(recalls),
        "k": k
    }
```

**Target:** Recall@10 ≥ 0.70 (tìm được 70% papers quan trọng trong top 10 kết quả)

---

### 1b. Summarizer Agent — Summary Quality

**Metrics:**
- **Faithfulness** — summary có bịa ra thông tin không có trong paper không?
- **Completeness** — có bỏ sót findings quan trọng không?

**Cách đo với LLM-as-judge:**
```python
FAITHFULNESS_PROMPT = """
You are evaluating an AI-generated summary of a research paper.

Original paper abstract:
{abstract}

Generated summary:
{summary}

Rate the faithfulness on a scale 1-5:
5 = All claims in summary are directly supported by the paper
4 = Minor paraphrasing, no hallucination
3 = Some claims are implied but not explicit
2 = One significant unsupported claim
1 = Multiple hallucinations

Output JSON: {{"score": int, "reason": str, "unsupported_claims": list}}
"""

def evaluate_summarizer(test_papers: List[Paper], summaries: List[PaperSummary]) -> dict:
    scores = []
    for paper, summary in zip(test_papers, summaries):
        result = judge_llm.invoke(
            FAITHFULNESS_PROMPT.format(
                abstract=paper.abstract,
                summary=summary.key_findings
            )
        )
        scores.append(result["score"])

    return {"faithfulness_mean": sum(scores) / len(scores)}
```

**Target:** Faithfulness ≥ 4.0/5.0

---

### 1c. Critic Agent — Contradiction Detection Precision/Recall

**Ground truth:** Tạo tay 15 cặp papers có contradiction đã biết (từ các surveys so sánh kết quả).

```python
CONTRADICTION_BENCHMARK = [
    {
        "paper_a": "arxiv:2304.01373",
        "paper_b": "arxiv:2305.06983",
        "has_contradiction": True,
        "contradiction_type": "accuracy_on_same_dataset"
    },
    {
        "paper_a": "arxiv:2301.04213",
        "paper_b": "arxiv:2302.11552",
        "has_contradiction": False
    },
    # ...
]

def evaluate_critic(benchmark: list) -> dict:
    tp = fp = fn = tn = 0
    for item in benchmark:
        detected = critic.check_contradiction(item["paper_a"], item["paper_b"])
        actual = item["has_contradiction"]

        if detected and actual:     tp += 1
        elif detected and not actual: fp += 1
        elif not detected and actual: fn += 1
        else:                         tn += 1

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

    return {"precision": precision, "recall": recall, "f1": f1}
```

**Target:** Precision ≥ 0.75, Recall ≥ 0.65

---

## Level 2: System-Level Evaluation

### End-to-End Report Quality

**Benchmark dataset:** 25 research questions với "reference reports" tạo từ actual survey papers.

```python
SYSTEM_BENCHMARK = [
    {
        "question": "What are the main approaches to reduce hallucination in LLMs?",
        "reference_findings": [
            "RLHF significantly reduces hallucination (Ouyang et al. 2022)",
            "RAG grounds responses in retrieved facts",
            "Self-consistency via multiple sampling helps",
            "Constitutional AI improves factuality"
        ],
        "reference_paper_ids": ["arxiv:2203.02155", "arxiv:2005.11401", ...]
    },
    # ... 24 câu nữa
]
```

**Metric 1: Finding Coverage**
```python
def finding_coverage(generated_findings: List[str], reference_findings: List[str]) -> float:
    """
    Dùng embedding similarity để check xem generated report có cover
    các findings trong reference không.
    """
    covered = 0
    for ref_finding in reference_findings:
        similarities = [
            cosine_similarity(embed(ref_finding), embed(gen))
            for gen in generated_findings
        ]
        if max(similarities) > 0.75:   # threshold
            covered += 1

    return covered / len(reference_findings)
```

**Metric 2: Citation Accuracy**
```python
def citation_accuracy(report: Report, benchmark: dict) -> float:
    """Bao nhiêu papers trong report là từ ground truth relevant set?"""
    cited_ids = extract_paper_ids_from_report(report)
    relevant_ids = set(benchmark["reference_paper_ids"])
    return len(set(cited_ids) & relevant_ids) / len(cited_ids) if cited_ids else 0
```

**Metric 3: Contradiction Accuracy**

So sánh contradictions hệ thống phát hiện với contradictions đã biết trong benchmark.

**Target:**
- Finding Coverage ≥ 0.65
- Citation Accuracy ≥ 0.70

---

### Self-Correction Effectiveness

Đo xem Critic + retry loop có thực sự cải thiện chất lượng không:

```python
def measure_self_correction_impact(questions: List[str]) -> dict:
    results_without_correction = []
    results_with_correction = []

    for q in questions:
        # Chạy không có retry (force approve sau iteration 1)
        r1 = run_system(q, max_retries=0)

        # Chạy với retry bình thường
        r2 = run_system(q, max_retries=3)

        results_without_correction.append(evaluate_report(r1))
        results_with_correction.append(evaluate_report(r2))

    improvement = (
        sum(results_with_correction) - sum(results_without_correction)
    ) / len(questions)

    return {
        "avg_score_without_correction": sum(results_without_correction) / len(questions),
        "avg_score_with_correction": sum(results_with_correction) / len(questions),
        "improvement": improvement
    }
```

**Target:** Hệ thống với self-correction cải thiện ≥ 10% so với không có.

---

## Level 3: Qualitative Evaluation

**Phương pháp:** Cho 5–10 người dùng thật (bạn cùng lớp, giảng viên) dùng hệ thống và trả lời bảng khảo sát.

**Bảng đánh giá (Likert 1–5):**

| Tiêu chí | 1 | 2 | 3 | 4 | 5 |
|----------|---|---|---|---|---|
| Báo cáo có đầy đủ thông tin không? | | | | | |
| Các trích dẫn có chính xác không? | | | | | |
| Hệ thống có tìm được papers quan trọng không? | | | | | |
| UI có dễ sử dụng không? | | | | | |
| Bạn có dùng lại tool này không? | | | | | |

---

## Bảng tóm tắt metrics và targets

| Component | Metric | Target | Actual |
|-----------|--------|--------|--------|
| Searcher | Recall@10 | ≥ 0.70 | TBD |
| Summarizer | Faithfulness (LLM judge) | ≥ 4.0/5 | TBD |
| Critic | Contradiction F1 | ≥ 0.70 | TBD |
| System | Finding Coverage | ≥ 0.65 | TBD |
| System | Citation Accuracy | ≥ 0.70 | TBD |
| System | Self-correction improvement | ≥ 10% | TBD |
| User study | Overall satisfaction | ≥ 4.0/5 | TBD |

---

## Cách chạy evaluation

```bash
# Chạy toàn bộ evaluation suite
python tests/evaluation/eval_runner.py --all

# Chạy từng component
python tests/evaluation/eval_runner.py --component searcher
python tests/evaluation/eval_runner.py --component summarizer
python tests/evaluation/eval_runner.py --component critic
python tests/evaluation/eval_runner.py --component system

# Output: evaluation_results.json + evaluation_report.md
```

```python
# tests/evaluation/eval_runner.py — structure
import argparse
import json
from datetime import datetime

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--component", default="all")
    args = parser.parse_args()

    results = {}

    if args.component in ("searcher", "all"):
        results["searcher"] = evaluate_searcher(BENCHMARK_QUERIES)

    if args.component in ("summarizer", "all"):
        results["summarizer"] = evaluate_summarizer(TEST_PAPERS, TEST_SUMMARIES)

    if args.component in ("critic", "all"):
        results["critic"] = evaluate_critic(CONTRADICTION_BENCHMARK)

    if args.component in ("system", "all"):
        results["system"] = evaluate_system(SYSTEM_BENCHMARK)

    # Save results
    with open("evaluation_results.json", "w") as f:
        json.dump({
            "timestamp": datetime.now().isoformat(),
            "results": results
        }, f, indent=2)

    print_summary(results)

if __name__ == "__main__":
    main()
```
