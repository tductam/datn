"""Live LMStudio OpenAI-compatible API tests."""

from __future__ import annotations

import os

import pytest
import requests

from src.models.llm_factory import get_llm
import src.models.llm_factory as llm_factory_module


def _normalize_base_url(raw_base_url: str) -> str:
    trimmed = raw_base_url.strip().rstrip("/")
    if trimmed.endswith("/v1"):
        return trimmed
    return f"{trimmed}/v1"


def _lmstudio_models_available(base_url: str) -> bool:
    try:
        response = requests.get(f"{base_url}/models", timeout=3)
        response.raise_for_status()
        payload = response.json()
        return isinstance(payload.get("data"), list)
    except Exception:
        return False


@pytest.mark.integration
@pytest.mark.asyncio
async def test_lmstudio_chat_completion_live():
    raw_base_url = os.environ.get("OPENAI_BASE_URL", "http://127.0.0.1:1234")
    base_url = _normalize_base_url(raw_base_url)

    if not _lmstudio_models_available(base_url):
        pytest.skip(f"LMStudio is not reachable at {base_url}")

    model_name = os.environ.get("LLM_MODEL", "google/gemma-4-e4b")

    llm_factory_module.OPENAI_BASE_URL = base_url
    llm_factory_module.OPENAI_JSON_RESPONSE_FORMAT = False
    llm = get_llm(provider="lmstudio", model=model_name, json_mode=False)

    response = await llm.ainvoke("Reply with exactly this token: LMSTUDIO_OK")
    content = getattr(response, "content", "")

    assert "LMSTUDIO_OK" in str(content)
