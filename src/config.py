"""Centralized configuration for the Research Agent system."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent


def _get_int(name: str, default: int) -> int:
    raw = os.environ.get(name, str(default))
    try:
        return int(raw)
    except ValueError:
        return default


def _get_float(name: str, default: float) -> float:
    raw = os.environ.get(name, str(default))
    try:
        return float(raw)
    except ValueError:
        return default


def _get_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default

    normalized = raw.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    return default


def _resolve_path(raw_path: str) -> str:
    path = Path(raw_path)
    if not path.is_absolute():
        path = (BASE_DIR / path).resolve()
    return str(path)


# --- LLM ---
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "")
ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY", "")
LLM_PROVIDER = os.environ.get("LLM_PROVIDER", "openai")
LLM_MODEL = os.environ.get("LLM_MODEL", "gpt-4o")
LLM_TEMPERATURE = _get_float("LLM_TEMPERATURE", 0.0)
OPENAI_BASE_URL = os.environ.get("OPENAI_BASE_URL", "").strip()
OPENAI_JSON_RESPONSE_FORMAT = _get_bool("OPENAI_JSON_RESPONSE_FORMAT", True)

# --- Storage ---
CHROMA_PATH = _resolve_path(os.environ.get("CHROMA_PATH", "./data/chroma"))
SQLITE_PATH = _resolve_path(os.environ.get("SQLITE_PATH", "./data/metadata.db"))
METRICS_PATH = _resolve_path(os.environ.get("METRICS_PATH", "./data/metrics"))
CHROMA_COLLECTION_NAME = os.environ.get("CHROMA_COLLECTION_NAME", "research_papers")

# --- Agent Config ---
MAX_CRITIQUE_ITERATIONS = _get_int("MAX_CRITIQUE_ITERATIONS", 3)
CRITIC_APPROVAL_MIN_CONFIDENCE = _get_float("CRITIC_APPROVAL_MIN_CONFIDENCE", 0.7)
MAX_PAPERS_PER_SEARCH = _get_int("MAX_PAPERS_PER_SEARCH", 10)
SEARCHER_MIN_RESULTS_PER_QUERY = _get_int("SEARCHER_MIN_RESULTS_PER_QUERY", 3)
SEARCHER_MAX_CONCURRENCY = _get_int("SEARCHER_MAX_CONCURRENCY", 4)
SEARCH_CACHE_TTL_SECONDS = _get_int("SEARCH_CACHE_TTL_SECONDS", 900)
SEARCH_CACHE_MAX_ENTRIES = _get_int("SEARCH_CACHE_MAX_ENTRIES", 500)
MIN_RELEVANCE_THRESHOLD = _get_float("MIN_RELEVANCE_THRESHOLD", 0.6)
ARXIV_RATE_LIMIT_SECONDS = _get_float("ARXIV_RATE_LIMIT_SECONDS", 3.0)
ARXIV_RATE_LIMIT_JITTER_SECONDS = _get_float("ARXIV_RATE_LIMIT_JITTER_SECONDS", 0.5)
ARXIV_LOOKUP_MAX_VERSIONS = _get_int("ARXIV_LOOKUP_MAX_VERSIONS", 5)
SUMMARIZER_MAX_CONCURRENCY = _get_int("SUMMARIZER_MAX_CONCURRENCY", 3)

# --- Academic APIs ---
SEMANTIC_SCHOLAR_API_KEY = os.environ.get("SEMANTIC_SCHOLAR_API_KEY", "")
SEMANTIC_SCHOLAR_BASE_URL = "https://api.semanticscholar.org/graph/v1"

# --- UI ---
STREAMLIT_PORT = _get_int("STREAMLIT_PORT", 8501)

# --- Logging ---
LOG_LEVEL = os.environ.get("LOG_LEVEL", "INFO")


def ensure_runtime_paths() -> None:
    """Create runtime directories if they do not exist."""
    Path(CHROMA_PATH).mkdir(parents=True, exist_ok=True)
    Path(METRICS_PATH).mkdir(parents=True, exist_ok=True)
    sqlite_parent = Path(SQLITE_PATH).parent
    sqlite_parent.mkdir(parents=True, exist_ok=True)
