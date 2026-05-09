"""Run-level metrics tracking and persistence utilities."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict
from uuid import uuid4

logger = logging.getLogger(__name__)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def initialize_run_metrics(existing: Dict[str, Any] | None, research_question: str = "") -> Dict[str, Any]:
    """Create or reuse a run metrics payload."""
    if isinstance(existing, dict) and existing.get("run_id"):
        return existing

    return {
        "run_id": uuid4().hex,
        "started_at": _utc_now_iso(),
        "research_question": research_question,
        "query_yield_per_source": {},
        "provider_requests": {},
        "provider_failures": {},
        "provider_failure_rate": {},
        "cache_lookups": 0,
        "cache_hits": 0,
        "cache_hit_rate": 0.0,
        "dedup_input_total": 0,
        "dedup_output_total": 0,
        "dedup_ratio": 0.0,
        "summarizer_total": 0,
        "summarizer_fallbacks": 0,
        "summarizer_fallback_ratio": 0.0,
        "approval_reason": "unknown",
        "approval_details": {},
        "metrics_path": None,
    }


def record_query_yield(metrics: Dict[str, Any], source: str, query: str, result_count: int) -> None:
    """Record query result counts per provider source."""
    yields = metrics.setdefault("query_yield_per_source", {})
    per_source = yields.setdefault(source, {"total_results": 0, "queries": []})
    per_source["total_results"] += max(0, int(result_count))
    per_source["queries"].append({"query": query, "results": max(0, int(result_count))})
    logger.info("[Metrics] query_yield source=%s results=%s", source, result_count)


def record_provider_request(metrics: Dict[str, Any], source: str) -> None:
    """Increment provider request counters."""
    requests = metrics.setdefault("provider_requests", {})
    requests[source] = int(requests.get(source, 0)) + 1


def record_provider_failure(metrics: Dict[str, Any], source: str, error_type: str) -> None:
    """Record provider failure classified by error type."""
    failures = metrics.setdefault("provider_failures", {})
    per_source = failures.setdefault(source, {"total": 0, "by_type": {}})
    per_source["total"] = int(per_source.get("total", 0)) + 1
    by_type = per_source.setdefault("by_type", {})
    by_type[error_type] = int(by_type.get(error_type, 0)) + 1
    logger.warning("[Metrics] provider_failure source=%s type=%s", source, error_type)


def record_cache_lookup(metrics: Dict[str, Any], lookups: int, hits: int) -> None:
    """Record cache lookups/hits to compute cache hit rate."""
    safe_lookups = max(0, int(lookups))
    safe_hits = max(0, int(hits))
    metrics["cache_lookups"] = int(metrics.get("cache_lookups", 0)) + safe_lookups
    metrics["cache_hits"] = int(metrics.get("cache_hits", 0)) + min(safe_hits, safe_lookups)
    logger.info("[Metrics] cache lookups=%s hits=%s", safe_lookups, safe_hits)


def record_dedup(metrics: Dict[str, Any], before: int, after: int) -> None:
    """Track dedup reduction over the run."""
    safe_before = max(0, int(before))
    safe_after = max(0, int(after))
    metrics["dedup_input_total"] = int(metrics.get("dedup_input_total", 0)) + safe_before
    metrics["dedup_output_total"] = int(metrics.get("dedup_output_total", 0)) + safe_after
    logger.info("[Metrics] dedup before=%s after=%s", safe_before, safe_after)


def record_summarizer_outcome(metrics: Dict[str, Any], total: int, fallbacks: int) -> None:
    """Track summarizer fallback frequency."""
    safe_total = max(0, int(total))
    safe_fallbacks = max(0, int(fallbacks))
    metrics["summarizer_total"] = int(metrics.get("summarizer_total", 0)) + safe_total
    metrics["summarizer_fallbacks"] = int(metrics.get("summarizer_fallbacks", 0)) + min(safe_total, safe_fallbacks)
    logger.info("[Metrics] summarizer total=%s fallbacks=%s", safe_total, safe_fallbacks)


def set_approval_reason(
    metrics: Dict[str, Any],
    *,
    approved_by_quality: bool,
    terminated_by_max_iter: bool,
    low_confidence_topics: list[str],
    confidence_score: float,
) -> None:
    """Persist final critic decision reason."""
    if approved_by_quality:
        reason = "approved_by_quality"
    elif terminated_by_max_iter:
        reason = "terminated_by_max_iter"
    elif not low_confidence_topics:
        reason = "low_confidence_score"
    else:
        reason = "insufficient_coverage"

    metrics["approval_reason"] = reason
    metrics["approval_details"] = {
        "approved_by_quality": approved_by_quality,
        "terminated_by_max_iter": terminated_by_max_iter,
        "low_confidence_topics": list(low_confidence_topics),
        "confidence_score": float(confidence_score),
    }
    logger.info("[Metrics] approval_reason=%s", reason)


def finalize_and_persist_metrics(metrics: Dict[str, Any], metrics_dir: str) -> Dict[str, Any]:
    """Compute aggregate rates and persist metrics as JSON."""
    cache_lookups = int(metrics.get("cache_lookups", 0))
    cache_hits = int(metrics.get("cache_hits", 0))
    metrics["cache_hit_rate"] = (cache_hits / cache_lookups) if cache_lookups else 0.0

    dedup_input = int(metrics.get("dedup_input_total", 0))
    dedup_output = int(metrics.get("dedup_output_total", 0))
    metrics["dedup_ratio"] = ((dedup_input - dedup_output) / dedup_input) if dedup_input else 0.0

    summarizer_total = int(metrics.get("summarizer_total", 0))
    summarizer_fallbacks = int(metrics.get("summarizer_fallbacks", 0))
    metrics["summarizer_fallback_ratio"] = (
        summarizer_fallbacks / summarizer_total if summarizer_total else 0.0
    )

    provider_requests = metrics.get("provider_requests", {})
    provider_failures = metrics.get("provider_failures", {})
    provider_failure_rate: Dict[str, float] = {}
    for source, request_count_raw in provider_requests.items():
        request_count = int(request_count_raw)
        failed = int(provider_failures.get(source, {}).get("total", 0))
        provider_failure_rate[source] = (failed / request_count) if request_count else 0.0
    metrics["provider_failure_rate"] = provider_failure_rate
    metrics["completed_at"] = _utc_now_iso()

    output_dir = Path(metrics_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"run_metrics_{metrics['run_id']}.json"
    output_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    metrics["metrics_path"] = str(output_path)
    logger.info("[Metrics] persisted path=%s", output_path)

    return metrics
