"""ArXiv tool tests."""

from __future__ import annotations

from unittest.mock import patch

import pytest

from src.tools.arxiv_tool import search_arxiv


@pytest.mark.asyncio
async def test_arxiv_search_returns_empty_on_exception():
    with patch("src.tools.arxiv_tool.asyncio.to_thread", side_effect=Exception("network")):
        papers = await search_arxiv("rag", max_results=2, year_from=2023)

    assert papers == []
