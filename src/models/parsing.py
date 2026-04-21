"""Shared parsing utilities for structured LLM responses."""

from __future__ import annotations

import json
import re
from typing import Any, Dict


def parse_json_object(raw_content: Any) -> Dict[str, Any]:
    """Parse and extract a JSON object from LLM output.

    This helper tolerates markdown code fences and surrounding prose.
    """
    if isinstance(raw_content, dict):
        return raw_content

    text = raw_content if isinstance(raw_content, str) else str(raw_content)
    text = text.strip()

    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    fenced_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    if fenced_match:
        parsed = json.loads(fenced_match.group(1))
        if isinstance(parsed, dict):
            return parsed

    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        parsed = json.loads(text[start : end + 1])
        if isinstance(parsed, dict):
            return parsed

    raise ValueError("Could not parse a JSON object from model response")
