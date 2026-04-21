"""Workflow graph tests."""

from __future__ import annotations

from src.graph.workflow import build_graph


def test_graph_compiles():
    graph = build_graph()
    assert graph is not None
