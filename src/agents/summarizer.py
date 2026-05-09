"""Summarizer agent: extract structured summaries for new papers."""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Dict, Iterable, List

from tenacity import retry, stop_after_attempt, wait_exponential

from src.config import SUMMARIZER_MAX_CONCURRENCY
from src.graph.state import ResearchState
from src.models.llm_factory import get_llm
from src.models.parsing import parse_json_object
from src.models.prompts import SUMMARIZER_PROMPT
from src.models.schemas import Paper, PaperSummary, ResearchConfig, SummarizerOutput
from src.tools.pdf_loader import load_pdf
from src.tools.vector_store import embed_and_store
from src.utils.errors import classify_error
from src.utils.metrics import initialize_run_metrics, record_summarizer_outcome

logger = logging.getLogger(__name__)


def _normalize_papers(raw_papers: Iterable[Any]) -> List[Paper]:
    output: List[Paper] = []
    for item in raw_papers:
        if isinstance(item, Paper):
            output.append(item)
        else:
            output.append(Paper.model_validate(item))
    return output


def _normalize_summaries(raw_summaries: Iterable[Any]) -> List[PaperSummary]:
    output: List[PaperSummary] = []
    for item in raw_summaries:
        if isinstance(item, PaperSummary):
            output.append(item)
        else:
            output.append(PaperSummary.model_validate(item))
    return output


def _merge_summaries(existing: List[PaperSummary], incoming: List[PaperSummary]) -> List[PaperSummary]:
    merged = {summary.paper_id: summary for summary in existing}
    for summary in incoming:
        merged[summary.paper_id] = summary
    return list(merged.values())


def _fallback_relevance_score(question: str, paper: Paper) -> float:
    q_tokens = {token.lower() for token in question.split() if len(token) > 3}
    text_blob = f"{paper.title} {paper.abstract}".lower()
    overlap = sum(1 for token in q_tokens if token in text_blob)

    if overlap >= 6:
        return 0.85
    if overlap >= 3:
        return 0.72
    if overlap >= 1:
        return 0.58
    return 0.42


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=1, max=8), reraise=True)
async def _call_summarizer_llm(prompt: str) -> SummarizerOutput:
    llm = get_llm(json_mode=True)
    result = await llm.ainvoke(prompt)
    parsed = parse_json_object(getattr(result, "content", "{}"))
    return SummarizerOutput.model_validate(parsed)


async def _summarize_one_paper(paper: Paper, question: str) -> tuple[PaperSummary, bool]:
    paper_text = paper.abstract
    if paper.pdf_url:
        extracted = await load_pdf(paper.pdf_url, max_pages=20)
        if extracted:
            paper_text = extracted

    # Keep prompt context bounded to avoid token overload.
    paper_text = paper_text[:18000]
    prompt = SUMMARIZER_PROMPT.format(
        research_question=question,
        paper_title=paper.title,
        paper_year=paper.year,
        paper_text=paper_text,
    )

    fallback_used = False
    try:
        structured = await _call_summarizer_llm(prompt)
    except Exception as exc:
        fallback_used = True
        error_info = classify_error(exc, source="summarizer.llm")
        logger.warning("[Summarizer] Fallback used for %s: %s", paper.id, error_info)
        structured = SummarizerOutput(
            relevance_score=_fallback_relevance_score(question, paper),
            key_findings=[paper.abstract[:280] or f"Unable to extract details for {paper.title}"],
            methodology="Fallback summary generated because LLM output was unavailable.",
            limitations=["Potential information loss due to fallback summarization."],
            datasets_used=[],
            claims=[],
        )

    summary = PaperSummary(
        paper_id=paper.id,
        title=paper.title,
        year=paper.year,
        relevance_score=structured.relevance_score,
        key_findings=structured.key_findings,
        methodology=structured.methodology,
        limitations=structured.limitations,
        datasets_used=structured.datasets_used,
        claims=structured.claims,
    )

    try:
        # Caching summary enables memory-based dedup in future runs.
        await asyncio.to_thread(embed_and_store, paper.id, summary)
    except Exception as exc:
        error_info = classify_error(exc, source="summarizer.cache_store")
        logger.warning("[Summarizer] Failed to cache summary for %s: %s", paper.id, error_info)

    return summary, fallback_used


async def _summarize_with_semaphore(
    semaphore: asyncio.Semaphore,
    paper: Paper,
    question: str,
) -> tuple[PaperSummary, bool]:
    async with semaphore:
        return await _summarize_one_paper(paper, question)


async def summarizer_node(state: ResearchState) -> Dict[str, Any]:
    """Summarize new papers and merge them with already cached summaries."""
    logger.info("[Summarizer] Starting")
    run_metrics = initialize_run_metrics(state.get("run_metrics"), research_question=state.get("research_question", ""))
    error_details = list(state.get("error_details") or [])

    raw_config = state.get("config")
    _ = raw_config if isinstance(raw_config, ResearchConfig) else ResearchConfig.model_validate(raw_config or {})
    question = state.get("research_question", "")

    new_papers = _normalize_papers(state.get("new_papers") or [])
    existing_summaries = _normalize_summaries(state.get("summaries") or [])

    if not new_papers:
        logger.info("[Summarizer] No new papers to summarize")
        return {"summaries": existing_summaries, "run_metrics": run_metrics, "error_details": error_details}

    semaphore = asyncio.Semaphore(max(1, SUMMARIZER_MAX_CONCURRENCY))
    tasks = [_summarize_with_semaphore(semaphore, paper, question) for paper in new_papers]
    results = await asyncio.gather(*tasks, return_exceptions=True)

    generated_summaries: List[PaperSummary] = []
    failure_count = 0
    fallback_count = 0
    for result in results:
        if isinstance(result, Exception):
            error_info = classify_error(result, source="summarizer.gather")
            logger.warning("[Summarizer] Unhandled paper summarization error: %s", error_info)
            error_details.append(error_info)
            failure_count += 1
            continue
        summary, fallback_used = result
        generated_summaries.append(summary)
        if fallback_used:
            fallback_count += 1

    record_summarizer_outcome(
        run_metrics,
        total=len(new_papers),
        fallbacks=fallback_count + failure_count,
    )

    merged = _merge_summaries(existing_summaries, generated_summaries)
    logger.info(
        "[Summarizer] Done generated=%s failed=%s fallbacks=%s total=%s",
        len(generated_summaries),
        failure_count,
        fallback_count,
        len(merged),
    )
    return {
        "summaries": merged,
        "run_metrics": run_metrics,
        "error_details": error_details,
        "error": f"Summarizer had {failure_count} unhandled failures" if failure_count else None,
    }
