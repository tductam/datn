"""Routing conditions used by the LangGraph workflow."""

from __future__ import annotations

from src.graph.state import ResearchState


def critic_routing(state: ResearchState) -> str:
    """Decide whether to retry search or proceed to writer."""
    if state.get("approved_by_quality", False) or state.get("critic_approved", False):
        return "approved"

    if state.get("terminated_by_max_iter", False):
        return "max_retry"

    return "retry_search"
