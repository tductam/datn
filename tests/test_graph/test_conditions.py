"""Condition routing tests."""

from __future__ import annotations

from src.graph.conditions import critic_routing


def test_critic_approves_when_ready():
    state = {
        "critique_iterations": 1,
        "low_confidence_topics": [],
        "critic_approved": False,
        "approved_by_quality": True,
        "terminated_by_max_iter": False,
    }
    assert critic_routing(state) == "approved"


def test_critic_retries_when_topics_missing():
    state = {
        "critique_iterations": 1,
        "low_confidence_topics": ["Multi-hop solutions"],
        "critic_approved": False,
        "approved_by_quality": False,
        "terminated_by_max_iter": False,
    }
    assert critic_routing(state) == "retry_search"


def test_critic_stops_on_max_retries():
    state = {
        "critique_iterations": 3,
        "low_confidence_topics": ["Still missing"],
        "critic_approved": False,
        "approved_by_quality": False,
        "terminated_by_max_iter": True,
    }
    assert critic_routing(state) == "max_retry"


def test_critic_defaults_to_retry():
    state = {
        "critique_iterations": 0,
        "low_confidence_topics": [],
        "critic_approved": False,
        "approved_by_quality": False,
        "terminated_by_max_iter": False,
    }
    assert critic_routing(state) == "retry_search"
