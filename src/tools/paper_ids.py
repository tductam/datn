"""Utilities for normalizing paper identifiers across providers."""

from __future__ import annotations

import re

_ARXIV_ID_PATTERN = re.compile(r"^\d{4}\.\d{4,5}(?:v\d+)?$", flags=re.IGNORECASE)
_ARXIV_VERSION_SUFFIX = re.compile(r"v\d+$", flags=re.IGNORECASE)


def _normalize_arxiv_payload(payload: str) -> str:
    raw = (payload or "").strip().lower()
    if not raw:
        return raw
    return _ARXIV_VERSION_SUFFIX.sub("", raw)


def _looks_like_arxiv_payload(payload: str) -> bool:
    value = (payload or "").strip().lower()
    return bool(_ARXIV_ID_PATTERN.match(value))


def canonicalize_paper_id(paper_id: str) -> str:
    """Return a canonical id for cross-source deduplication and cache lookup."""
    raw = (paper_id or "").strip()
    if not raw:
        return raw

    if ":" not in raw:
        if _looks_like_arxiv_payload(raw):
            return f"arxiv:{_normalize_arxiv_payload(raw)}"
        return raw

    prefix, payload = raw.split(":", 1)
    normalized_prefix = prefix.strip().lower()
    normalized_payload = payload.strip()

    if normalized_prefix == "arxiv":
        return f"arxiv:{_normalize_arxiv_payload(normalized_payload)}"
    if normalized_prefix == "doi":
        return f"doi:{normalized_payload.lower()}"
    if normalized_prefix == "s2" and _looks_like_arxiv_payload(normalized_payload):
        return f"arxiv:{_normalize_arxiv_payload(normalized_payload)}"

    return f"{normalized_prefix}:{normalized_payload}"


def expand_lookup_aliases(paper_id: str, max_arxiv_versions: int = 5) -> list[str]:
    """Expand a canonical id into aliases for backward-compatible lookups."""
    canonical = canonicalize_paper_id(paper_id)
    if not canonical:
        return []

    aliases = [canonical]
    if canonical.startswith("arxiv:"):
        payload = canonical.split(":", 1)[1]
        aliases.extend(f"arxiv:{payload}v{version}" for version in range(1, max_arxiv_versions + 1))

    seen: set[str] = set()
    deduped: list[str] = []
    for alias in aliases:
        if alias in seen:
            continue
        seen.add(alias)
        deduped.append(alias)

    return deduped
