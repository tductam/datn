"""Searcher agent: execute academic search queries and deduplicate papers."""

from __future__ import annotations

import asyncio
import logging
import re
from typing import Any, Dict, Iterable, List

from tenacity import retry, stop_after_attempt, wait_exponential

from src.graph.state import ResearchState
from src.models.llm_factory import get_llm
from src.models.parsing import parse_json_object
from src.models.prompts import SEARCHER_RETRY_PROMPT
from src.models.schemas import Paper, ResearchConfig, SearcherRetryOutput
from src.tools.arxiv_tool import search_arxiv
from src.tools.semantic_scholar import search_papers

logger = logging.getLogger(__name__)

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
    for paper in papers:
        score = _paper_relevance_score(paper, keywords)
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
    seen_ids: set[str] = set()
    unique: List[Paper] = []

    for paper in papers:
        if paper.id in seen_ids:
            continue
        seen_ids.add(paper.id)
        unique.append(paper)

    return unique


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
        logger.warning("[Searcher] Retry query generation failed, using fallback: %s", exc)
        fallback = [f"{topic} {state.get('research_question', '')} {config.year_from}" for topic in low_confidence_topics]
        return list(dict.fromkeys(query.strip() for query in fallback if query.strip()))


async def searcher_node(state: ResearchState) -> Dict[str, Any]:
    """Run search queries against ArXiv and Semantic Scholar."""
    logger.info("[Searcher] Starting")

    raw_config = state.get("config")
    config = raw_config if isinstance(raw_config, ResearchConfig) else ResearchConfig.model_validate(raw_config or {})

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
            "error": "No search queries available.",
        }

    per_query_limit = max(1, config.max_papers // max(1, len(queries) * 2))

    tasks = []
    for query in queries:
        tasks.append(search_arxiv(query=query, max_results=per_query_limit, year_from=config.year_from))
        tasks.append(search_papers(query=query, limit=per_query_limit, year_from=config.year_from))

    results = await asyncio.gather(*tasks, return_exceptions=True)

    collected: List[Paper] = []
    errors: List[str] = []

    for result in results:
        if isinstance(result, Exception):
            errors.append(str(result))
            continue
        collected.extend(result)

    summarized_ids = {summary.paper_id for summary in (state.get("summaries") or [])}
    deduplicated = [paper for paper in _deduplicate_papers(collected) if paper.id not in summarized_ids]
    filtered = _rerank_and_filter_papers(deduplicated, state, config)

    logger.info("[Searcher] Done papers=%s errors=%s", len(filtered), len(errors))
    return {
        "raw_papers": filtered,
        "search_iterations": state.get("search_iterations", 0) + 1,
        "error": f"Searcher had {len(errors)} tool errors" if errors and not filtered else None,
    }
