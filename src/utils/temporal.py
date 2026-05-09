"""Temporal constraint parsing and scope checks for research questions."""

from __future__ import annotations

import re
from typing import Optional, TypedDict


class TemporalConstraint(TypedDict):
    """Parsed year scope extracted from a user question."""

    year_from: Optional[int]
    year_to: Optional[int]
    explicit: bool
    strict: bool
    source: str


_YEAR = r"(19\d{2}|20\d{2}|21\d{2})"
_RANGE_PATTERN = re.compile(rf"\b(?:from|between)?\s*{_YEAR}\s*(?:-|–|to|and)\s*{_YEAR}\b", flags=re.IGNORECASE)
_SINCE_PATTERN = re.compile(rf"\b(?:since|from|after)\s+{_YEAR}\b", flags=re.IGNORECASE)
_UNTIL_PATTERN = re.compile(rf"\b(?:before|until|up to|through)\s+{_YEAR}\b", flags=re.IGNORECASE)
_IN_YEAR_PATTERN = re.compile(rf"\b(?:in|during|for)\s+{_YEAR}\b", flags=re.IGNORECASE)
_ANY_YEAR_PATTERN = re.compile(rf"\b{_YEAR}\b")


def _safe_year(raw: str | int | None) -> Optional[int]:
    if raw is None:
        return None
    try:
        value = int(raw)
    except (TypeError, ValueError):
        return None
    if 1900 <= value <= 2100:
        return value
    return None


def parse_temporal_constraints(question: str, default_year_from: int) -> TemporalConstraint:
    """Extract temporal year constraints from the research question."""
    text = (question or "").strip()
    default_from = _safe_year(default_year_from)

    if not text:
        return {
            "year_from": default_from,
            "year_to": None,
            "explicit": False,
            "strict": False,
            "source": "config_default",
        }

    match_range = _RANGE_PATTERN.search(text)
    if match_range:
        y1 = _safe_year(match_range.group(1))
        y2 = _safe_year(match_range.group(2))
        if y1 is not None and y2 is not None:
            return {
                "year_from": min(y1, y2),
                "year_to": max(y1, y2),
                "explicit": True,
                "strict": True,
                "source": "query_range",
            }

    match_single = _IN_YEAR_PATTERN.search(text)
    if match_single:
        year = _safe_year(match_single.group(1))
        if year is not None:
            return {
                "year_from": year,
                "year_to": year,
                "explicit": True,
                "strict": True,
                "source": "query_single_year",
            }

    match_since = _SINCE_PATTERN.search(text)
    match_until = _UNTIL_PATTERN.search(text)
    if match_since or match_until:
        since_year = _safe_year(match_since.group(1)) if match_since else None
        until_year = _safe_year(match_until.group(1)) if match_until else None
        if since_year is None and until_year is None:
            since_year = default_from
        return {
            "year_from": since_year if since_year is not None else default_from,
            "year_to": until_year,
            "explicit": True,
            "strict": True,
            "source": "query_bound",
        }

    all_years = [_safe_year(match.group(1)) for match in _ANY_YEAR_PATTERN.finditer(text)]
    normalized_years = sorted({year for year in all_years if year is not None})
    if len(normalized_years) >= 2:
        return {
            "year_from": normalized_years[0],
            "year_to": normalized_years[-1],
            "explicit": True,
            "strict": True,
            "source": "query_multi_year",
        }

    if len(normalized_years) == 1:
        year = normalized_years[0]
        return {
            "year_from": year,
            "year_to": year,
            "explicit": True,
            "strict": True,
            "source": "query_single_year",
        }

    return {
        "year_from": default_from,
        "year_to": None,
        "explicit": False,
        "strict": False,
        "source": "config_default",
    }


def is_year_in_scope(year: int, year_from: Optional[int], year_to: Optional[int]) -> bool:
    """Return whether a paper year is inside configured temporal scope."""
    if year_from is not None and year < year_from:
        return False
    if year_to is not None and year > year_to:
        return False
    return True
