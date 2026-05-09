"""ArXiv search tool wrapper."""

from __future__ import annotations

import asyncio
import logging
import random
from typing import List

import arxiv

from src.config import ARXIV_RATE_LIMIT_JITTER_SECONDS, ARXIV_RATE_LIMIT_SECONDS, MAX_PAPERS_PER_SEARCH
from src.models.schemas import Paper, PaperSource
from src.tools.paper_ids import canonicalize_paper_id
from src.utils.errors import classify_error

logger = logging.getLogger(__name__)


def _extract_arxiv_id(entry_id: str | None) -> str:
    """Normalize arXiv entry ids to stable short identifiers."""
    if not entry_id:
        return "unknown"
    normalized = canonicalize_paper_id(f"arxiv:{entry_id.rstrip('/').split('/')[-1]}")
    return normalized.split(":", 1)[1]


def _run_search(query: str, max_results: int, year_from: int) -> List[Paper]:
    client = arxiv.Client()
    search = arxiv.Search(
        query=query,
        max_results=max_results * 2,
        sort_by=arxiv.SortCriterion.Relevance,
    )

    papers: List[Paper] = []
    seen_ids: set[str] = set()

    for result in client.results(search):
        published_year = getattr(result.published, "year", 0)
        if published_year < year_from:
            continue

        short_id = _extract_arxiv_id(getattr(result, "entry_id", None))
        paper_id = f"arxiv:{short_id}"
        if paper_id in seen_ids:
            continue

        seen_ids.add(paper_id)
        papers.append(
            Paper(
                id=paper_id,
                title=(result.title or "").strip(),
                authors=[a.name for a in result.authors[:5]],
                abstract=(result.summary or "").strip(),
                year=published_year,
                pdf_url=getattr(result, "pdf_url", None),
                source=PaperSource.ARXIV,
            )
        )

        if len(papers) >= max_results:
            break

    return papers


async def search_arxiv(query: str, max_results: int | None = None, year_from: int = 2020) -> List[Paper]:
    """Search ArXiv and return normalized papers."""
    effective_max = max_results or MAX_PAPERS_PER_SEARCH
    logger.info("ArXiv search query='%s' max=%s year_from=%s", query, effective_max, year_from)

    max_attempts = 3
    for attempt in range(1, max_attempts + 1):
        try:
            # Rate limit to avoid API throttling.
            base_wait = ARXIV_RATE_LIMIT_SECONDS * (2 ** (attempt - 1))
            wait_seconds = base_wait + random.uniform(0, max(0.0, ARXIV_RATE_LIMIT_JITTER_SECONDS))
            await asyncio.sleep(wait_seconds)
            papers = await asyncio.to_thread(_run_search, query, effective_max, year_from)
            logger.info("ArXiv returned %s papers for query='%s'", len(papers), query)
            return papers
        except Exception as exc:
            error_info = classify_error(exc, source="arxiv.search")
            logger.warning(
                "ArXiv search failed query='%s' attempt=%s/%s error=%s",
                query,
                attempt,
                max_attempts,
                error_info,
            )
            if not error_info["retryable"] or attempt >= max_attempts:
                return []

    return []
