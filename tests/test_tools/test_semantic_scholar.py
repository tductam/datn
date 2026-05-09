"""Semantic Scholar tool tests."""

from __future__ import annotations

from unittest.mock import AsyncMock, patch

import pytest

from src.tools.semantic_scholar import search_papers


@pytest.mark.asyncio
async def test_semantic_scholar_filters_missing_abstract():
    raw_data = [
        {
            "title": "Valid",
            "authors": [{"name": "A"}],
            "year": 2024,
            "abstract": "Has abstract",
            "paperId": "pid-1",
            "externalIds": {},
            "citationCount": 3,
        },
        {
            "title": "Invalid",
            "authors": [{"name": "B"}],
            "year": 2024,
            "abstract": "",
            "paperId": "pid-2",
            "externalIds": {},
        },
    ]

    with patch("src.tools.semantic_scholar.asyncio.to_thread", new=AsyncMock(return_value=raw_data)):
        papers = await search_papers("rag", limit=5, year_from=2020)

    assert len(papers) == 1
    assert papers[0].id == "s2:pid-1"


@pytest.mark.asyncio
async def test_semantic_scholar_prefers_canonical_arxiv_identifier():
    raw_data = [
        {
            "title": "Has ArXiv id",
            "authors": [{"name": "A"}],
            "year": 2024,
            "abstract": "Has abstract",
            "paperId": "pid-1",
            "externalIds": {"ArXiv": "2310.11511v1"},
            "citationCount": 3,
        }
    ]

    with patch("src.tools.semantic_scholar.asyncio.to_thread", new=AsyncMock(return_value=raw_data)):
        papers = await search_papers("rag", limit=5, year_from=2020)

    assert len(papers) == 1
    assert papers[0].id == "arxiv:2310.11511"


@pytest.mark.asyncio
async def test_semantic_scholar_prioritizes_doi_over_arxiv():
    raw_data = [
        {
            "title": "Has DOI and ArXiv",
            "authors": [{"name": "A"}],
            "year": 2024,
            "abstract": "Has abstract",
            "paperId": "pid-1",
            "externalIds": {"DOI": "10.1000/ABC", "ArXiv": "2310.11511v1"},
            "citationCount": 3,
        }
    ]

    with patch("src.tools.semantic_scholar.asyncio.to_thread", new=AsyncMock(return_value=raw_data)):
        papers = await search_papers("rag", limit=5, year_from=2020)

    assert len(papers) == 1
    assert papers[0].id == "doi:10.1000/abc"
