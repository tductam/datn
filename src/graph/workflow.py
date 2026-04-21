"""LangGraph workflow assembly for the research synthesis pipeline."""

from __future__ import annotations

from langgraph.graph import END, StateGraph

from src.agents.critic import critic_node
from src.agents.memory import memory_check_node
from src.agents.planner import planner_node
from src.agents.searcher import searcher_node
from src.agents.summarizer import summarizer_node
from src.agents.writer import writer_node
from src.graph.conditions import critic_routing
from src.graph.state import ResearchState


def build_graph():
    """Build and compile the LangGraph workflow."""
    graph = StateGraph(ResearchState)

    graph.add_node("planner", planner_node)
    graph.add_node("searcher", searcher_node)
    graph.add_node("memory", memory_check_node)
    graph.add_node("summarizer", summarizer_node)
    graph.add_node("critic", critic_node)
    graph.add_node("writer", writer_node)

    graph.set_entry_point("planner")
    graph.add_edge("planner", "searcher")
    graph.add_edge("searcher", "memory")
    graph.add_edge("memory", "summarizer")
    graph.add_edge("summarizer", "critic")

    graph.add_conditional_edges(
        "critic",
        critic_routing,
        {
            "retry_search": "searcher",
            "approved": "writer",
            "max_retry": "writer",
        },
    )
    graph.add_edge("writer", END)

    return graph.compile()
