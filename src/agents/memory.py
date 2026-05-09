"""Memory agent: split new papers from already processed papers."""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Dict, List

from src.graph.state import ResearchState
from src.models.schemas import Paper, PaperSummary
from src.tools.paper_ids import canonicalize_paper_id
from src.tools.vector_store import get_existing_ids, get_summary
from src.utils.errors import classify_error
from src.utils.metrics import initialize_run_metrics, record_cache_lookup

logger = logging.getLogger(__name__)


def _normalize_papers(raw_papers: List[Any]) -> List[Paper]:
    papers: List[Paper] = []
    for item in raw_papers:
        if isinstance(item, Paper):
            paper = item
        else:
            paper = Paper.model_validate(item)
        canonical_id = canonicalize_paper_id(paper.id)
        if canonical_id != paper.id:
            paper = paper.model_copy(update={"id": canonical_id})
        papers.append(paper)
    return papers


def _normalize_summaries(raw_summaries: List[Any]) -> List[PaperSummary]:
    summaries: List[PaperSummary] = []
    for item in raw_summaries:
        if isinstance(item, PaperSummary):
            summaries.append(item)
        else:
            summaries.append(PaperSummary.model_validate(item))
    return summaries


def _merge_summaries(existing: List[PaperSummary], incoming: List[PaperSummary]) -> List[PaperSummary]:
    merged_by_id: dict[str, PaperSummary] = {}

    for summary in existing:
        merged_by_id[summary.paper_id] = summary

    for summary in incoming:
        merged_by_id[summary.paper_id] = summary

    return list(merged_by_id.values())


async def memory_check_node(state: ResearchState) -> Dict[str, Any]:
    """Check vector store cache and return new papers to summarize."""
    logger.info("[Memory] Starting")
    run_metrics = initialize_run_metrics(state.get("run_metrics"), research_question=state.get("research_question", ""))
    error_details = list(state.get("error_details") or [])

    raw_papers = _normalize_papers(state.get("raw_papers") or [])
    if not raw_papers:
        logger.info("[Memory] No papers to process")
        return {
            "new_papers": [],
            "already_processed": [],
            "summaries": _normalize_summaries(state.get("summaries") or []),
            "run_metrics": run_metrics,
            "error_details": error_details,
        }

    paper_ids = [paper.id for paper in raw_papers]

    try:
        existing_ids = await asyncio.to_thread(get_existing_ids, paper_ids)
    except Exception as exc:
        error_info = classify_error(exc, source="memory.get_existing_ids")
        logger.warning("[Memory] get_existing_ids failed, treating all as new: %s", error_info)
        error_details.append(error_info)
        existing_ids = []

    record_cache_lookup(run_metrics, lookups=len(paper_ids), hits=len(existing_ids))

    existing_set = set(existing_ids)
    new_papers = [paper for paper in raw_papers if paper.id not in existing_set]

    cached_summaries: List[PaperSummary] = []
    for paper_id in existing_ids:
        try:
            summary = await asyncio.to_thread(get_summary, paper_id)
        except Exception as exc:
            error_info = classify_error(exc, source="memory.get_summary")
            logger.warning("[Memory] get_summary failed for %s: %s", paper_id, error_info)
            error_details.append(error_info)
            summary = None

        if summary is not None:
            cached_summaries.append(summary)

    prior_summaries = _normalize_summaries(state.get("summaries") or [])
    merged_summaries = _merge_summaries(prior_summaries, cached_summaries)

    logger.info(
        "[Memory] Done new_papers=%s cached=%s",
        len(new_papers),
        len(cached_summaries),
    )

    return {
        "new_papers": new_papers,
        "already_processed": existing_ids,
        "summaries": merged_summaries,
        "run_metrics": run_metrics,
        "error_details": error_details,
    }
