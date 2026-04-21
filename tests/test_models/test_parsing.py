"""Parsing utility tests."""

from __future__ import annotations

import pytest

from src.models.parsing import parse_json_object


def test_parse_json_direct_object():
    parsed = parse_json_object('{"a": 1, "b": "x"}')
    assert parsed == {"a": 1, "b": "x"}


def test_parse_json_from_fenced_block():
    raw = """```json
{"score": 4, "reason": "ok"}
```"""
    parsed = parse_json_object(raw)
    assert parsed["score"] == 4


def test_parse_json_from_surrounding_text():
    raw = "model output: {\"value\": 42, \"valid\": true} end"
    parsed = parse_json_object(raw)
    assert parsed["value"] == 42


def test_parse_json_raises_for_invalid_input():
    with pytest.raises(ValueError):
        parse_json_object("not a valid json payload")
