"""LLM factory tests."""

from __future__ import annotations

import pytest

from src.models.llm_factory import get_llm


def test_unknown_provider_raises():
    with pytest.raises(ValueError):
        get_llm(provider="unknown-provider")
