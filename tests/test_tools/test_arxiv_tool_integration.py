"""Live integration tests for ArXiv tool."""

from __future__ import annotations

import pytest

from src.tools.arxiv_tool import search_arxiv


@pytest.mark.integration
@pytest.mark.asyncio
async def test_arxiv_live_search_returns_recent_papers():
    papers = await search_arxiv(
        query="retrieval augmented generation",
        max_results=2,
        year_from=2022,
    )

    if not papers:
        pytest.skip("ArXiv returned no results; network/rate limit may be unavailable in current environment")

    assert all(paper.source.value == "arxiv" for paper in papers)
    assert all(paper.year >= 2022 for paper in papers)
