"""Vector store utility tests."""

from __future__ import annotations

from src.tools.vector_store import get_existing_ids


def test_get_existing_ids_empty_input():
    assert get_existing_ids([]) == []
