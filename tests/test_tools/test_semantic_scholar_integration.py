"""Live integration tests for Semantic Scholar tool."""

from __future__ import annotations

import pytest

from src.tools.semantic_scholar import search_papers


@pytest.mark.integration
@pytest.mark.asyncio
async def test_semantic_scholar_live_search_returns_structured_data():
    papers = await search_papers(
        query="multi-hop retrieval augmented generation",
        limit=3,
        year_from=2020,
    )

    if not papers:
        pytest.skip("Semantic Scholar returned no results; service may be unavailable or rate-limited")

    assert all(paper.id.startswith(("s2:", "arxiv:", "doi:")) for paper in papers)
    assert all(paper.abstract for paper in papers)
