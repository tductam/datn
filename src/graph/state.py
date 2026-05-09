"""Shared LangGraph state schema for the research workflow."""

from __future__ import annotations

from typing import Annotated, Any, Dict, List, Optional, TypedDict

from langgraph.graph.message import add_messages

from src.models.schemas import Contradiction, Paper, PaperSummary, Report, ResearchConfig


class ResearchState(TypedDict, total=False):
    """Mutable-through-merge shared state for LangGraph nodes."""

    # Input
    research_question: str
    config: ResearchConfig

    # Planner output
    subtopics: List[str]
    search_queries: List[str]
    question_year_from: Optional[int]
    question_year_to: Optional[int]
    question_year_explicit: bool
    question_year_strict: bool
    question_year_source: str

    # Searcher output
    raw_papers: List[Paper]
    search_iterations: int

    # Memory output
    already_processed: List[str]
    new_papers: List[Paper]

    # Summarizer output
    summaries: List[PaperSummary]

    # Critic output
    contradictions: List[Contradiction]
    low_confidence_topics: List[str]
    critic_approved: bool
    approved_by_quality: bool
    terminated_by_max_iter: bool
    critique_iterations: int
    confidence_score: float
    critique_summary: str

    # Writer output
    final_report: Optional[Report]

    # Metadata
    run_metrics: Dict[str, Any]
    error_details: List[Dict[str, Any]]
    messages: Annotated[list, add_messages]
    error: Optional[str]
