"""Optional end-to-end external tool smoke tests."""

from __future__ import annotations

import pytest

from src.tools.arxiv_tool import search_arxiv
from src.tools.semantic_scholar import search_papers


@pytest.mark.integration
@pytest.mark.asyncio
async def test_live_external_tools_smoke():
    arxiv_results = await search_arxiv("RAG benchmarking", max_results=1, year_from=2021)
    s2_results = await search_papers("RAG benchmarking", limit=1, year_from=2021)

    if not arxiv_results and not s2_results:
        pytest.skip("Both external sources returned empty results in this environment")

    assert isinstance(arxiv_results, list)
    assert isinstance(s2_results, list)
