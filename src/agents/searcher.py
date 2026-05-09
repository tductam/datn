"""Searcher agent: execute academic search queries and deduplicate papers."""

from __future__ import annotations

import asyncio
import logging
import math
import re
import time
from typing import Any, Dict, Iterable, List

from tenacity import retry, stop_after_attempt, wait_exponential

from src.config import (
    SEARCH_CACHE_MAX_ENTRIES,
    SEARCH_CACHE_TTL_SECONDS,
    SEARCHER_MAX_CONCURRENCY,
    SEARCHER_MIN_RESULTS_PER_QUERY,
)
from src.graph.state import ResearchState
from src.models.llm_factory import get_llm
from src.models.parsing import parse_json_object
from src.models.prompts import SEARCHER_RETRY_PROMPT
from src.models.schemas import Paper, ResearchConfig, SearcherRetryOutput
from src.tools.arxiv_tool import search_arxiv
from src.tools.paper_ids import canonicalize_paper_id
from src.tools.semantic_scholar import search_papers
from src.utils.errors import classify_error
from src.utils.metrics import (
    initialize_run_metrics,
    record_cache_lookup,
    record_dedup,
    record_provider_failure,
    record_provider_request,
    record_query_yield,
)
from src.utils.temporal import is_year_in_scope

logger = logging.getLogger(__name__)
_SEARCH_CACHE: dict[tuple[str, str, int, int], tuple[float, List[Paper]]] = {}

_TOKEN_PATTERN = re.compile(r"[a-zA-Z0-9]+")
_SEARCH_STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "how",
    "in",
    "is",
    "it",
    "its",
    "limitations",
    "model",
    "models",
    "of",
    "on",
    "or",
    "that",
    "the",
    "their",
    "to",
    "what",
    "with",
}


def _extract_keywords(text: str) -> set[str]:
    tokens = _TOKEN_PATTERN.findall((text or "").lower())
    return {token for token in tokens if len(token) > 2 and token not in _SEARCH_STOPWORDS}


def _build_query_keywords(state: ResearchState) -> set[str]:
    keywords: set[str] = set()
    keywords.update(_extract_keywords(state.get("research_question", "")))
    for topic in state.get("subtopics") or []:
        keywords.update(_extract_keywords(topic))
    return keywords


def _paper_relevance_score(paper: Paper, keywords: set[str]) -> float:
    if not keywords:
        return 0.0

    paper_tokens = _extract_keywords(f"{paper.title} {paper.abstract}")
    if not paper_tokens:
        return 0.0

    overlap = len(paper_tokens.intersection(keywords))
    return overlap / max(1, len(keywords))


def _rerank_and_filter_papers(
    papers: List[Paper],
    state: ResearchState,
    config: ResearchConfig,
) -> List[Paper]:
    if not papers:
        return []

    keywords = _build_query_keywords(state)
    if not keywords:
        return papers[: config.max_papers]

    scored: List[tuple[float, Paper]] = []
    question_year_from = state.get("question_year_from")
    question_year_to = state.get("question_year_to")
    temporal_explicit = bool(state.get("question_year_explicit"))

    for paper in papers:
        score = _paper_relevance_score(paper, keywords)
        if temporal_explicit and not is_year_in_scope(paper.year, question_year_from, question_year_to):
            # Keep but penalize out-of-scope papers so in-scope evidence dominates ranking.
            score *= 0.35
        scored.append((score, paper))

    scored.sort(
        key=lambda item: (item[0], item[1].citation_count or 0, item[1].year),
        reverse=True,
    )

    max_score = scored[0][0]
    dynamic_threshold = max(0.02, max_score * 0.4)
    filtered = [paper for score, paper in scored if score > 0 and score >= dynamic_threshold]

    if not filtered:
        # Keep top results if lexical overlap is too weak for this query style.
        filtered = [paper for _, paper in scored[: min(3, len(scored))]]

    selected = filtered[: config.max_papers]
    logger.info(
        "[Searcher] Relevance rerank kept %s/%s papers (threshold=%.3f, max_score=%.3f)",
        len(selected),
        len(papers),
        dynamic_threshold,
        max_score,
    )
    return selected


def _deduplicate_papers(papers: Iterable[Paper]) -> List[Paper]:
    best_by_id: dict[str, Paper] = {}
    for paper in papers:
        canonical_id = canonicalize_paper_id(paper.id)
        normalized_paper = paper if paper.id == canonical_id else paper.model_copy(update={"id": canonical_id})
        incumbent = best_by_id.get(canonical_id)
        if incumbent is None:
            best_by_id[canonical_id] = normalized_paper
            continue

        candidate_rank = (
            normalized_paper.citation_count or 0,
            len(normalized_paper.abstract or ""),
            normalized_paper.year,
        )
        incumbent_rank = (
            incumbent.citation_count or 0,
            len(incumbent.abstract or ""),
            incumbent.year,
        )
        if candidate_rank > incumbent_rank:
            best_by_id[canonical_id] = normalized_paper

    return list(best_by_id.values())


@retry(stop=stop_after_attempt(2), wait=wait_exponential(multiplier=1, min=1, max=6), reraise=True)
async def _call_retry_query_llm(prompt: str) -> SearcherRetryOutput:
    llm = get_llm(json_mode=True)
    result = await llm.ainvoke(prompt)
    parsed = parse_json_object(getattr(result, "content", "{}"))
    return SearcherRetryOutput.model_validate(parsed)


async def _generate_targeted_queries(state: ResearchState, config: ResearchConfig) -> List[str]:
    low_confidence_topics = state.get("low_confidence_topics") or []
    if not low_confidence_topics:
        return []

    existing_titles = [paper.title for paper in state.get("raw_papers") or []]
    existing_titles.extend(summary.title for summary in state.get("summaries") or [])

    prompt = SEARCHER_RETRY_PROMPT.format(
        research_question=state.get("research_question", ""),
        low_confidence_topics="\n".join(f"- {topic}" for topic in low_confidence_topics),
        existing_paper_titles="\n".join(f"- {title}" for title in existing_titles[:40]),
    )

    try:
        structured = await _call_retry_query_llm(prompt)
        queries: List[str] = []
        for item in structured.targeted_queries:
            queries.extend(item.queries[:3])
        return list(dict.fromkeys(q for q in queries if q.strip()))
    except Exception as exc:
        error_info = classify_error(exc, source="searcher.retry_query_llm")
        logger.warning("[Searcher] Retry query generation failed, using fallback: %s", error_info)
        fallback = [f"{topic} {state.get('research_question', '')} {config.year_from}" for topic in low_confidence_topics]
        return list(dict.fromkeys(query.strip() for query in fallback if query.strip()))


def _compute_per_query_limit(config: ResearchConfig, query_count: int, *, is_retry: bool) -> int:
    if query_count <= 0:
        return 0

    # Build a broader candidate pool before reranking, especially for the first iteration.
    multiplier = 4 if is_retry else 6
    target_pool = max(config.max_papers, query_count * multiplier)
    per_query = math.ceil(target_pool / (query_count * 2))
    return max(SEARCHER_MIN_RESULTS_PER_QUERY, min(10, per_query))


async def _search_source_with_cache(
    source: str,
    query: str,
    limit: int,
    year_from: int,
) -> tuple[List[Paper], bool]:
    cache_key = (source, query.strip().lower(), limit, year_from)
    now_ts = time.monotonic()
    cached = _SEARCH_CACHE.get(cache_key)
    if cached is not None:
        cached_at, payload = cached
        if now_ts - cached_at <= max(0, SEARCH_CACHE_TTL_SECONDS):
            return list(payload), True
        _SEARCH_CACHE.pop(cache_key, None)

    if source == "arxiv":
        result = await search_arxiv(query=query, max_results=limit, year_from=year_from)
    elif source == "semantic_scholar":
        result = await search_papers(query=query, limit=limit, year_from=year_from)
    else:
        raise ValueError(f"Unknown search source: {source}")

    if len(_SEARCH_CACHE) >= max(1, SEARCH_CACHE_MAX_ENTRIES):
        oldest_key = min(_SEARCH_CACHE, key=lambda key: _SEARCH_CACHE[key][0])
        _SEARCH_CACHE.pop(oldest_key, None)
    _SEARCH_CACHE[cache_key] = (now_ts, list(result))
    return result, False


async def _search_task(
    semaphore: asyncio.Semaphore,
    source: str,
    query: str,
    limit: int,
    year_from: int,
) -> Dict[str, Any]:
    async with semaphore:
        try:
            papers, cache_hit = await _search_source_with_cache(source=source, query=query, limit=limit, year_from=year_from)
            return {
                "source": source,
                "query": query,
                "papers": papers,
                "cache_hit": cache_hit,
                "error": None,
            }
        except Exception as exc:
            return {
                "source": source,
                "query": query,
                "papers": [],
                "cache_hit": False,
                "error": classify_error(exc, source=f"searcher.{source}"),
            }


async def searcher_node(state: ResearchState) -> Dict[str, Any]:
    """Run search queries against ArXiv and Semantic Scholar."""
    logger.info("[Searcher] Starting")

    raw_config = state.get("config")
    config = raw_config if isinstance(raw_config, ResearchConfig) else ResearchConfig.model_validate(raw_config or {})
    run_metrics = initialize_run_metrics(state.get("run_metrics"), research_question=state.get("research_question", ""))

    if state.get("low_confidence_topics"):
        queries = await _generate_targeted_queries(state, config)
        logger.info("[Searcher] Running targeted retry search with %s queries", len(queries))
    else:
        queries = list(dict.fromkeys((state.get("search_queries") or [])))
        logger.info("[Searcher] Running initial search with %s queries", len(queries))

    if not queries:
        logger.warning("[Searcher] No queries available")
        return {
            "raw_papers": [],
            "search_iterations": state.get("search_iterations", 0) + 1,
            "run_metrics": run_metrics,
            "error": "No search queries available.",
        }

    effective_year_from = max(config.year_from, state.get("question_year_from") or config.year_from)
    per_query_limit = _compute_per_query_limit(
        config=config,
        query_count=len(queries),
        is_retry=bool(state.get("low_confidence_topics")),
    )
    logger.info(
        "[Searcher] Effective limits per_query=%s year_from=%s year_to=%s",
        per_query_limit,
        effective_year_from,
        state.get("question_year_to"),
    )

    semaphore = asyncio.Semaphore(max(1, SEARCHER_MAX_CONCURRENCY))
    tasks = []
    for query in queries:
        record_provider_request(run_metrics, "arxiv")
        record_provider_request(run_metrics, "semantic_scholar")
        tasks.append(_search_task(semaphore, "arxiv", query, per_query_limit, effective_year_from))
        tasks.append(_search_task(semaphore, "semantic_scholar", query, per_query_limit, effective_year_from))

    results = await asyncio.gather(*tasks)

    collected: List[Paper] = []
    errors: List[Dict[str, Any]] = []

    for result in results:
        source = result["source"]
        query = result["query"]
        papers = result["papers"]
        cache_hit = bool(result["cache_hit"])
        error_info = result["error"]

        record_cache_lookup(run_metrics, lookups=1, hits=1 if cache_hit else 0)
        if error_info:
            record_provider_failure(run_metrics, source=source, error_type=error_info["type"])
            errors.append(error_info)
            continue
        record_query_yield(run_metrics, source=source, query=query, result_count=len(papers))
        collected.extend(papers)

    dedup_before = len(collected)
    summarized_ids = {canonicalize_paper_id(summary.paper_id) for summary in (state.get("summaries") or [])}
    deduplicated = [paper for paper in _deduplicate_papers(collected) if paper.id not in summarized_ids]
    record_dedup(run_metrics, before=dedup_before, after=len(deduplicated))
    filtered = _rerank_and_filter_papers(deduplicated, state, config)

    logger.info("[Searcher] Done papers=%s errors=%s", len(filtered), len(errors))
    return {
        "raw_papers": filtered,
        "search_iterations": state.get("search_iterations", 0) + 1,
        "run_metrics": run_metrics,
        "error_details": (state.get("error_details") or []) + errors,
        "error": f"Searcher had {len(errors)} tool errors" if errors and not filtered else None,
    }
