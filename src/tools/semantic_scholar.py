"""Semantic Scholar search tool wrapper."""

from __future__ import annotations

import asyncio
import logging
from typing import List, Optional

import requests

from src.config import SEMANTIC_SCHOLAR_API_KEY, SEMANTIC_SCHOLAR_BASE_URL
from src.models.schemas import Paper, PaperSource

logger = logging.getLogger(__name__)

DEFAULT_FIELDS = [
    "title",
    "authors",
    "year",
    "abstract",
    "citationCount",
    "influentialCitationCount",
    "openAccessPdf",
    "externalIds",
    "paperId",
]


def _extract_paper_id(item: dict) -> str:
    external_ids = item.get("externalIds") or {}
    value = external_ids.get("ArXiv") or external_ids.get("DOI") or item.get("paperId") or "unknown"
    return f"s2:{value}"


def _request_semantic_scholar(query: str, limit: int, fields: List[str]) -> List[dict]:
    headers = {}
    if SEMANTIC_SCHOLAR_API_KEY:
        headers["x-api-key"] = SEMANTIC_SCHOLAR_API_KEY

    response = requests.get(
        f"{SEMANTIC_SCHOLAR_BASE_URL}/paper/search",
        params={"query": query, "limit": limit, "fields": ",".join(fields)},
        headers=headers,
        timeout=30,
    )
    response.raise_for_status()
    payload = response.json()
    return payload.get("data", [])


async def search_papers(
    query: str,
    limit: int = 10,
    fields: Optional[List[str]] = None,
    year_from: int = 2020,
) -> List[Paper]:
    """Search Semantic Scholar and normalize results to Paper models."""
    selected_fields = fields or DEFAULT_FIELDS
    logger.info("Semantic Scholar search query='%s' limit=%s", query, limit)

    try:
        raw_items = await asyncio.to_thread(_request_semantic_scholar, query, limit, selected_fields)
    except requests.RequestException as exc:
        logger.warning("Semantic Scholar request failed for query='%s': %s", query, exc)
        return []
    except Exception as exc:
        logger.warning("Semantic Scholar unexpected error for query='%s': %s", query, exc)
        return []

    papers: List[Paper] = []
    seen_ids: set[str] = set()

    for item in raw_items:
        abstract = item.get("abstract") or ""
        year = item.get("year") or 0
        if not abstract or year < year_from:
            continue

        paper_id = _extract_paper_id(item)
        if paper_id in seen_ids:
            continue
        seen_ids.add(paper_id)

        open_access_pdf = item.get("openAccessPdf") or {}
        pdf_url = open_access_pdf.get("url")

        papers.append(
            Paper(
                id=paper_id,
                title=(item.get("title") or "").strip(),
                authors=[author.get("name", "") for author in (item.get("authors") or [])[:5]],
                abstract=abstract.strip(),
                year=year,
                pdf_url=pdf_url,
                source=PaperSource.SEMANTIC_SCHOLAR,
                citation_count=item.get("citationCount"),
            )
        )

    logger.info("Semantic Scholar returned %s papers for query='%s'", len(papers), query)
    return papers
