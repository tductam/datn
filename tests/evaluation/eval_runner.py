"""Evaluation runner with integrated metrics for research synthesis pipeline.

Runs evaluation across:
- Retrieval (Recall@K)
- Summary quality (faithfulness)
- Contradiction detection (precision/recall)
- Evidence coverage
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List, Optional
import statistics

from metrics import (
    RunMetrics, RecallAtK, FaithfulnessScore, ContradictionMetrics,
    CoverageMetrics, combine_runs, export_metrics
)

ROOT = Path(__file__).resolve().parent


def _load_json(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def evaluate_retrieval(retrieved_papers: List[str], 
                      relevant_papers: List[str],
                      k: int = 10) -> RecallAtK:
    """Compute Recall@K for retrieval evaluation."""
    relevant_set = set(relevant_papers)
    retrieved_set = set(retrieved_papers[:k])
    correct = len(retrieved_set & relevant_set)
    total_relevant = len(relevant_set)
    return RecallAtK(k=k, relevant_retrieved=correct, total_relevant=total_relevant)


def evaluate_faithfulness(summaries: List[dict]) -> List[FaithfulnessScore]:
    """Evaluate summary faithfulness from ground truth scores.
    
    Expects: [{"paper_id": "...", "score": 4, "issues": [...]}]
    """
    results = []
    for summary in summaries:
        results.append(FaithfulnessScore(
            paper_id=summary["paper_id"],
            score=summary.get("score", 3),  # default to neutral
            issues=summary.get("issues", [])
        ))
    return results


def evaluate_contradictions(detected: List[dict],
                            ground_truth: List[dict]) -> ContradictionMetrics:
    """Evaluate contradiction detection precision/recall.
    
    Expects detected and ground_truth to be lists of contradiction objects.
    """
    detected_set = {(c["paper1"], c["paper2"], c["metric"]) for c in detected}
    truth_set = {(c["paper1"], c["paper2"], c["metric"]) for c in ground_truth}
    
    correct = len(detected_set & truth_set)
    false_positives = len(detected_set - truth_set)
    false_negatives = len(truth_set - detected_set)
    
    return ContradictionMetrics(
        detected_contradictions=len(detected),
        true_contradictions=len(ground_truth),
        correct_detections=correct,
        false_positives=false_positives,
        false_negatives=false_negatives
    )


def evaluate_coverage(claims: List[dict]) -> CoverageMetrics:
    """Evaluate evidence coverage for claims.
    
    Expects: [{"text": "...", "evidence_count": 2, "papers": [...]}]
    """
    claims_with_evidence = sum(1 for c in claims if c.get("evidence_count", 0) >= 2)
    total_claims = len(claims)
    avg_papers = statistics.mean([c.get("evidence_count", 0) for c in claims]) if claims else 0.0
    temporal_met = all(c.get("temporal_scope_met", True) for c in claims) if claims else True
    
    return CoverageMetrics(
        claims_with_evidence=claims_with_evidence,
        total_claims=total_claims,
        avg_papers_per_claim=avg_papers,
        temporal_scope_met=temporal_met
    )


def load_benchmark_evaluation(benchmark_file: Path) -> List[RunMetrics]:
    """Load pre-computed benchmark evaluation results."""
    benchmark = _load_json(benchmark_file)
    runs = []
    
    for run in benchmark.get("runs", []):
        recall_10 = None
        if run.get("recall_at_10"):
            r = run["recall_at_10"]
            recall_10 = RecallAtK(k=10, 
                                 relevant_retrieved=r["relevant_retrieved"],
                                 total_relevant=r["total_relevant"])
        
        recall_20 = None
        if run.get("recall_at_20"):
            r = run["recall_at_20"]
            recall_20 = RecallAtK(k=20,
                                 relevant_retrieved=r["relevant_retrieved"],
                                 total_relevant=r["total_relevant"])
        
        faithfulness = []
        for f in run.get("faithfulness", []):
            faithfulness.append(FaithfulnessScore(
                paper_id=f["paper_id"],
                score=f["score"],
                issues=f.get("issues", [])
            ))
        
        contradiction = None
        if run.get("contradiction"):
            c = run["contradiction"]
            contradiction = ContradictionMetrics(
                detected_contradictions=c["detected"],
                true_contradictions=c["ground_truth"],
                correct_detections=c["correct"],
                false_positives=c["false_positives"],
                false_negatives=c["false_negatives"]
            )
        
        coverage = None
        if run.get("coverage"):
            cov = run["coverage"]
            coverage = CoverageMetrics(
                claims_with_evidence=cov["claims_with_evidence"],
                total_claims=cov["total_claims"],
                avg_papers_per_claim=cov["avg_papers_per_claim"],
                temporal_scope_met=cov.get("temporal_met", True)
            )
        
        runs.append(RunMetrics(
            run_id=run["run_id"],
            recall_at_10=recall_10,
            recall_at_20=recall_20,
            faithfulness_scores=faithfulness,
            contradiction_metrics=contradiction,
            coverage=coverage,
            query_yield=run.get("query_yield", {}),
            cache_hit_rate=run.get("cache_hit_rate", 0.0)
        ))
    
    return runs


def run_component_eval(component: str) -> dict:
    """Run evaluation for specified component."""
    benchmark_questions = _load_json(ROOT / "benchmark_questions.json")
    contradiction_benchmark = _load_json(ROOT / "contradiction_benchmark.json")
    
    # Load or compute results
    try:
        eval_results = _load_json(ROOT / "evaluation_results.json")
    except FileNotFoundError:
        eval_results = {
            "component": component,
            "benchmark_questions": len(benchmark_questions),
            "contradiction_cases": len(contradiction_benchmark),
            "note": "Compute evaluation by running pipeline on benchmark questions.",
        }
    
    return eval_results


def generate_report(runs: List[RunMetrics], output_path: Path) -> str:
    """Generate human-readable evaluation report."""
    lines = [
        "# EVALUATION REPORT",
        "",
        f"Runs evaluated: {len(runs)}",
        "",
    ]
    
    for run in runs:
        lines.append(str(run))
        lines.append("")
    
    summary = combine_runs(runs)
    lines.append("## AGGREGATE SUMMARY")
    lines.append(json.dumps(summary, indent=2))
    
    report = "\n".join(lines)
    output_path.write_text(report, encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run evaluation for research agent")
    parser.add_argument("--all", action="store_true", help="Run all component evaluations")
    parser.add_argument("--component", type=str, default="all", help="Component name to evaluate")
    parser.add_argument("--export", type=str, help="Export aggregated metrics to JSON file")
    args = parser.parse_args()
    
    component = "all" if args.all else args.component
    result = run_component_eval(component)
    
    output_path = ROOT / "evaluation_results.json"
    output_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    
    print(json.dumps(result, indent=2))
    print(f"Saved results to {output_path}")
    
    if args.export:
        export_path = Path(args.export)
        # Load sample runs (replace with actual runs when available)
        runs = []
        export_metrics(runs, str(export_path))
        print(f"Exported metrics to {export_path}")


if __name__ == "__main__":
    main()

