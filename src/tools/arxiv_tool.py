"""ArXiv search tool wrapper."""

from __future__ import annotations

import asyncio
import logging
from typing import List

import arxiv

from src.config import ARXIV_RATE_LIMIT_SECONDS, MAX_PAPERS_PER_SEARCH
from src.models.schemas import Paper, PaperSource

logger = logging.getLogger(__name__)


def _extract_arxiv_id(entry_id: str | None) -> str:
    """Normalize arXiv entry ids to stable short identifiers."""
    if not entry_id:
        return "unknown"
    return entry_id.rstrip("/").split("/")[-1]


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

    try:
        # Rate limit to avoid API throttling.
        await asyncio.sleep(ARXIV_RATE_LIMIT_SECONDS)
        papers = await asyncio.to_thread(_run_search, query, effective_max, year_from)
        logger.info("ArXiv returned %s papers for query='%s'", len(papers), query)
        return papers
    except Exception as exc:
        logger.warning("ArXiv search failed for query='%s': %s", query, exc)
        return []
