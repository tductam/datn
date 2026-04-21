"""Routing conditions used by the LangGraph workflow."""

from __future__ import annotations

from src.config import MAX_CRITIQUE_ITERATIONS
from src.graph.state import ResearchState


def critic_routing(state: ResearchState) -> str:
    """Decide whether to retry search or proceed to writer."""
    current_iteration = state.get("critique_iterations", 0)

    if current_iteration >= MAX_CRITIQUE_ITERATIONS:
        return "max_retry"

    if state.get("low_confidence_topics"):
        return "retry_search"

    if state.get("critic_approved", False):
        return "approved"

    return "retry_search"
