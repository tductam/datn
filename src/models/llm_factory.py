"""Factory for creating chat model instances based on configured provider."""

from __future__ import annotations

import logging
from typing import Optional

from src.config import (
    ANTHROPIC_API_KEY,
    LLM_MODEL,
    LLM_PROVIDER,
    LLM_TEMPERATURE,
    OPENAI_BASE_URL,
    OPENAI_API_KEY,
    OPENAI_JSON_RESPONSE_FORMAT,
)

logger = logging.getLogger(__name__)


def _normalize_openai_base_url(raw_base_url: str) -> str:
    base_url = (raw_base_url or "").strip().rstrip("/")
    if not base_url:
        return ""
    if base_url.endswith("/v1"):
        return base_url
    return f"{base_url}/v1"


def get_llm(
    provider: Optional[str] = None,
    model: Optional[str] = None,
    temperature: Optional[float] = None,
    json_mode: bool = True,
):
    """Create a LangChain chat model instance."""
    selected_provider = (provider or LLM_PROVIDER).lower()
    selected_model = model or LLM_MODEL
    selected_temp = LLM_TEMPERATURE if temperature is None else temperature

    logger.info(
        "Creating LLM provider=%s model=%s temp=%s",
        selected_provider,
        selected_model,
        selected_temp,
    )

    if selected_provider in {"openai", "openai_compatible", "lmstudio"}:
        normalized_base_url = _normalize_openai_base_url(OPENAI_BASE_URL)

        api_key = OPENAI_API_KEY
        if not api_key and (normalized_base_url or selected_provider in {"openai_compatible", "lmstudio"}):
            # Local OpenAI-compatible servers (LMStudio, vLLM, etc.) typically accept a dummy key.
            api_key = "local-openai-compatible"

        if not api_key:
            raise ValueError("OPENAI_API_KEY is required for OpenAI provider when OPENAI_BASE_URL is not set")

        from langchain_openai import ChatOpenAI

        kwargs = {
            "model": selected_model,
            "temperature": selected_temp,
            "api_key": api_key,
        }

        if normalized_base_url:
            kwargs["base_url"] = normalized_base_url

        use_response_format = json_mode and OPENAI_JSON_RESPONSE_FORMAT
        if selected_provider == "lmstudio" and not OPENAI_JSON_RESPONSE_FORMAT:
            use_response_format = False

        if use_response_format:
            kwargs["model_kwargs"] = {"response_format": {"type": "json_object"}}

        return ChatOpenAI(**kwargs)

    if selected_provider == "anthropic":
        if not ANTHROPIC_API_KEY:
            raise ValueError("ANTHROPIC_API_KEY is required for Anthropic provider")

        from langchain_anthropic import ChatAnthropic

        return ChatAnthropic(
            model=selected_model or "claude-3-5-sonnet-20241022",
            temperature=selected_temp,
            max_tokens=4096,
            api_key=ANTHROPIC_API_KEY,
        )

    if selected_provider == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(
            model=selected_model or "llama3.2",
            temperature=selected_temp,
            format="json" if json_mode else None,
        )

    raise ValueError(f"Unknown LLM provider: {selected_provider}")
