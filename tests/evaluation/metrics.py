"""
Evaluation metrics for research synthesis quality.

Implements:
- Retrieval Recall@K: does the system find all relevant papers?
- Summary Faithfulness: does the summary match the paper content?
- Contradiction Precision/Recall: does critic correctly detect conflicts?
- Evidence Coverage: did system retrieve sufficient evidence for conclusions?
"""

import json
from typing import List, Optional, Tuple, Dict, Any
from dataclasses import dataclass
from enum import Enum
import statistics


class MetricType(str, Enum):
    """Types of evaluation metrics."""
    RECALL_AT_K = "recall_at_k"
    FAITHFULNESS = "faithfulness"
    CONTRADICTION_PRECISION = "contradiction_precision"
    CONTRADICTION_RECALL = "contradiction_recall"
    COVERAGE = "coverage"
    QUERY_YIELD = "query_yield"
    CACHE_HIT_RATE = "cache_hit_rate"


@dataclass
class RecallAtK:
    """Recall@K metric for retrieval evaluation.
    
    Measures: Of K papers retrieved, what % are actually relevant?
    """
    k: int
    relevant_retrieved: int  # papers that are both retrieved and relevant
    total_relevant: int      # papers that are relevant (ground truth)
    
    def compute(self) -> float:
        """Return recall@k as decimal (0.0 - 1.0)."""
        if self.total_relevant == 0:
            return 1.0  # perfect if no relevant papers expected
        return min(1.0, self.relevant_retrieved / self.total_relevant)
    
    def __str__(self) -> str:
        return f"Recall@{self.k}={self.compute():.3f} ({self.relevant_retrieved}/{self.total_relevant})"


@dataclass
class FaithfulnessScore:
    """Summary faithfulness metric.
    
    Evaluates: does the summary accurately represent the paper?
    Scored 1-5:
    - 5 = all claims match paper
    - 4 = minor omissions or slight paraphrasing
    - 3 = major points correct, some detail loss
    - 2 = significant misrepresentation
    - 1 = fundamentally wrong
    """
    paper_id: str
    score: int  # 1-5
    issues: List[str]  # list of specific issues found
    
    def __post_init__(self):
        if not 1 <= self.score <= 5:
            raise ValueError(f"Faithfulness score must be 1-5, got {self.score}")
    
    def is_faithful(self, threshold: int = 4) -> bool:
        """True if score meets threshold."""
        return self.score >= threshold


@dataclass
class ContradictionMetrics:
    """Critic's contradiction detection metrics.
    
    Precision: of detected contradictions, how many are real?
    Recall: of real contradictions, how many did system detect?
    """
    detected_contradictions: int
    true_contradictions: int      # from ground truth
    correct_detections: int       # TP
    false_positives: int          # FP
    false_negatives: int          # FN
    
    @property
    def precision(self) -> Optional[float]:
        """TP / (TP + FP)."""
        denom = self.correct_detections + self.false_positives
        if denom == 0:
            return None
        return self.correct_detections / denom
    
    @property
    def recall(self) -> Optional[float]:
        """TP / (TP + FN)."""
        denom = self.correct_detections + self.false_negatives
        if denom == 0:
            return None
        return self.correct_detections / denom
    
    @property
    def f1(self) -> Optional[float]:
        """Harmonic mean of precision and recall."""
        if self.precision is None or self.recall is None:
            return None
        if self.precision + self.recall == 0:
            return 0.0
        return 2 * (self.precision * self.recall) / (self.precision + self.recall)
    
    def __str__(self) -> str:
        p = f"{self.precision:.3f}" if self.precision is not None else "N/A"
        r = f"{self.recall:.3f}" if self.recall is not None else "N/A"
        f1 = f"{self.f1:.3f}" if self.f1 is not None else "N/A"
        return f"Contradiction: P={p}, R={r}, F1={f1}"


@dataclass
class CoverageMetrics:
    """Evidence coverage evaluation.
    
    Measures whether system retrieved sufficient evidence for each claim.
    """
    claims_with_evidence: int      # claims backed by ≥2 papers
    total_claims: int
    avg_papers_per_claim: float
    temporal_scope_met: bool       # did system respect year constraints?
    
    @property
    def coverage_ratio(self) -> float:
        """Fraction of claims with sufficient evidence."""
        if self.total_claims == 0:
            return 1.0
        return self.claims_with_evidence / self.total_claims
    
    def __str__(self) -> str:
        return (f"Coverage: {self.coverage_ratio:.1%} claims evidenced "
                f"({self.claims_with_evidence}/{self.total_claims}), "
                f"avg {self.avg_papers_per_claim:.1f} papers/claim")


@dataclass
class RunMetrics:
    """Aggregated metrics for a single system run."""
    run_id: str
    recall_at_10: Optional[RecallAtK]
    recall_at_20: Optional[RecallAtK]
    faithfulness_scores: List[FaithfulnessScore]
    contradiction_metrics: Optional[ContradictionMetrics]
    coverage: Optional[CoverageMetrics]
    query_yield: Dict[str, int]  # {source: num_papers}
    cache_hit_rate: float
    
    def compute_summary(self) -> Dict[str, Any]:
        """Return summary dict for JSON export."""
        faith_scores = [s.score for s in self.faithfulness_scores]
        
        return {
            "run_id": self.run_id,
            "recall": {
                "recall_at_10": self.recall_at_10.compute() if self.recall_at_10 else None,
                "recall_at_20": self.recall_at_20.compute() if self.recall_at_20 else None,
            },
            "faithfulness": {
                "avg_score": statistics.mean(faith_scores) if faith_scores else None,
                "count": len(faith_scores),
                "min": min(faith_scores) if faith_scores else None,
                "max": max(faith_scores) if faith_scores else None,
            },
            "contradiction": {
                "precision": self.contradiction_metrics.precision if self.contradiction_metrics else None,
                "recall": self.contradiction_metrics.recall if self.contradiction_metrics else None,
                "f1": self.contradiction_metrics.f1 if self.contradiction_metrics else None,
            },
            "coverage": {
                "ratio": self.coverage.coverage_ratio if self.coverage else None,
                "temporal_met": self.coverage.temporal_scope_met if self.coverage else None,
            },
            "query_yield": self.query_yield,
            "cache_hit_rate": self.cache_hit_rate,
        }
    
    def __str__(self) -> str:
        lines = [
            f"=== Run {self.run_id} ===",
            str(self.recall_at_10) if self.recall_at_10 else "Recall@10: N/A",
            str(self.recall_at_20) if self.recall_at_20 else "Recall@20: N/A",
        ]
        if self.faithfulness_scores:
            avg = statistics.mean([s.score for s in self.faithfulness_scores])
            lines.append(f"Faithfulness: avg {avg:.2f}/5 ({len(self.faithfulness_scores)} papers)")
        if self.contradiction_metrics:
            lines.append(str(self.contradiction_metrics))
        if self.coverage:
            lines.append(str(self.coverage))
        lines.append(f"Query yield: {self.query_yield}")
        lines.append(f"Cache hit rate: {self.cache_hit_rate:.1%}")
        return "\n".join(lines)


def combine_runs(runs: List[RunMetrics]) -> Dict[str, Any]:
    """Aggregate metrics across multiple runs for trend analysis."""
    if not runs:
        return {}
    
    all_recall_10 = [r.recall_at_10.compute() for r in runs if r.recall_at_10]
    all_recall_20 = [r.recall_at_20.compute() for r in runs if r.recall_at_20]
    all_faith = [s.score for r in runs for s in r.faithfulness_scores]
    
    # Aggregate contradictions
    total_correct = sum(r.contradiction_metrics.correct_detections 
                        for r in runs if r.contradiction_metrics)
    total_fp = sum(r.contradiction_metrics.false_positives 
                   for r in runs if r.contradiction_metrics)
    total_fn = sum(r.contradiction_metrics.false_negatives 
                   for r in runs if r.contradiction_metrics)
    
    precision = total_correct / (total_correct + total_fp) if (total_correct + total_fp) > 0 else None
    recall = total_correct / (total_correct + total_fn) if (total_correct + total_fn) > 0 else None
    
    return {
        "runs": len(runs),
        "recall_at_10_avg": statistics.mean(all_recall_10) if all_recall_10 else None,
        "recall_at_10_std": statistics.stdev(all_recall_10) if len(all_recall_10) > 1 else None,
        "recall_at_20_avg": statistics.mean(all_recall_20) if all_recall_20 else None,
        "recall_at_20_std": statistics.stdev(all_recall_20) if len(all_recall_20) > 1 else None,
        "faithfulness_avg": statistics.mean(all_faith) if all_faith else None,
        "faithfulness_std": statistics.stdev(all_faith) if len(all_faith) > 1 else None,
        "contradiction_precision": precision,
        "contradiction_recall": recall,
    }


def export_metrics(runs: List[RunMetrics], output_path: str) -> None:
    """Save aggregated metrics to JSON for reporting."""
    summary = combine_runs(runs)
    with open(output_path, "w") as f:
        json.dump(summary, f, indent=2)
