"""PDF loader tests."""

from __future__ import annotations

import pytest

from src.tools.pdf_loader import load_pdf


@pytest.mark.asyncio
async def test_load_pdf_returns_empty_for_blank_url():
    content = await load_pdf("")
    assert content == ""
