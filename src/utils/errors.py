"""Structured error classification utilities."""

from __future__ import annotations

import asyncio
import json
from typing import Optional, TypedDict

import requests
from pydantic import ValidationError


class ErrorInfo(TypedDict):
    """Normalized error schema used across the pipeline."""

    type: str
    source: str
    retryable: bool
    message: str
    status_code: Optional[int]


def classify_error(exc: BaseException, source: str) -> ErrorInfo:
    """Map an exception to a stable, structured error payload."""
    status_code: Optional[int] = None

    if isinstance(exc, requests.RequestException):
        status_code = getattr(getattr(exc, "response", None), "status_code", None)
        if status_code == 429:
            return {
                "type": "rate_limit",
                "source": source,
                "retryable": True,
                "message": str(exc),
                "status_code": status_code,
            }
        return {
            "type": "network_error",
            "source": source,
            "retryable": status_code in {None, 408, 425, 500, 502, 503, 504},
            "message": str(exc),
            "status_code": status_code,
        }

    if isinstance(exc, (json.JSONDecodeError, ValidationError)):
        return {
            "type": "parse_error",
            "source": source,
            "retryable": False,
            "message": str(exc),
            "status_code": status_code,
        }

    if isinstance(exc, (asyncio.TimeoutError, TimeoutError, ConnectionError)):
        return {
            "type": "network_error",
            "source": source,
            "retryable": True,
            "message": str(exc),
            "status_code": status_code,
        }

    if isinstance(exc, ValueError):
        return {
            "type": "parse_error",
            "source": source,
            "retryable": False,
            "message": str(exc),
            "status_code": status_code,
        }

    return {
        "type": "unknown",
        "source": source,
        "retryable": False,
        "message": str(exc),
        "status_code": status_code,
    }
