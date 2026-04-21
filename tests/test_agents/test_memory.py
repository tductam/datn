"""Memory agent tests."""

from __future__ import annotations

from unittest.mock import patch

import pytest

from src.agents.memory import memory_check_node


@pytest.mark.asyncio
async def test_memory_separates_new_and_cached(sample_state, sample_summaries):
    with patch("src.agents.memory.get_existing_ids", return_value=["arxiv:2310.11511"]):
        with patch("src.agents.memory.get_summary", return_value=sample_summaries[0]):
            result = await memory_check_node(sample_state)

    assert len(result["new_papers"]) == 2
    assert "arxiv:2310.11511" in result["already_processed"]
    assert len(result["summaries"]) == 1


@pytest.mark.asyncio
async def test_memory_handles_store_failure(sample_state):
    with patch("src.agents.memory.get_existing_ids", side_effect=Exception("Chroma unavailable")):
        result = await memory_check_node(sample_state)

    assert len(result["new_papers"]) == len(sample_state["raw_papers"])
    assert result["already_processed"] == []
