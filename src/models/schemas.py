"""Pydantic data models for the Research Agent system."""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import List, Literal, Optional

from pydantic import BaseModel, Field, model_validator


class DepthLevel(str, Enum):
    """Supported research depth levels."""

    QUICK = "quick"
    STANDARD = "standard"
    COMPREHENSIVE = "comprehensive"


class PaperSource(str, Enum):
    """Supported paper data sources."""

    ARXIV = "arxiv"
    SEMANTIC_SCHOLAR = "semantic_scholar"
    WEB = "web"


class Paper(BaseModel):
    """Raw paper metadata from search providers."""

    id: str
    title: str
    authors: List[str]
    abstract: str
    year: int
    pdf_url: Optional[str] = None
    source: PaperSource
    citation_count: Optional[int] = None


class Claim(BaseModel):
    """A verifiable claim extracted from a paper."""

    text: str
    metric: Optional[str] = None
    value: Optional[float] = None
    dataset: Optional[str] = None
    confidence: Literal["high", "medium", "low"] = "medium"

    @model_validator(mode="before")
    @classmethod
    def normalize_claim_text(cls, data: object) -> object:
        """Allow both 'text' and legacy 'claim' field names from LLM outputs."""
        if isinstance(data, dict) and "text" not in data and "claim" in data:
            updated = dict(data)
            updated["text"] = updated.pop("claim")
            return updated
        return data


class PaperSummary(BaseModel):
    """Structured summary output of the Summarizer agent."""

    paper_id: str
    title: str
    year: Optional[int] = None
    relevance_score: float = Field(ge=0.0, le=1.0)
    key_findings: List[str]
    methodology: str
    limitations: List[str]
    datasets_used: List[str] = Field(default_factory=list)
    claims: List[Claim] = Field(default_factory=list)
    processed_at: datetime = Field(default_factory=datetime.now)


class Contradiction(BaseModel):
    """A contradiction identified between two paper claims."""

    paper_a_id: str
    paper_b_id: str
    claim_a: Claim
    claim_b: Claim
    severity: Literal["high", "medium", "low"]
    explanation: str


class ResearchConfig(BaseModel):
    """User research configuration for one run."""

    depth: DepthLevel = DepthLevel.STANDARD
    max_papers: int = Field(default=15, ge=5, le=50)
    year_from: int = Field(default=2020, ge=2000, le=2030)
    preferred_sources: List[PaperSource] = Field(
        default_factory=lambda: [PaperSource.ARXIV, PaperSource.SEMANTIC_SCHOLAR]
    )
    language: str = "en"


class Report(BaseModel):
    """Final synthesis report."""

    research_question: str
    executive_summary: str
    key_findings: List[str]
    contradictions: List[Contradiction] = Field(default_factory=list)
    research_gaps: List[str] = Field(default_factory=list)
    papers_analyzed: int
    confidence_score: float = Field(ge=0.0, le=1.0)
    generated_at: datetime = Field(default_factory=datetime.now)
    raw_markdown: str


class PlannerOutput(BaseModel):
    """Expected structured output from Planner agent."""

    subtopics: List[str] = Field(min_length=3, max_length=5)
    search_queries: List[str] = Field(min_length=2, max_length=8)
    estimated_papers_needed: int = Field(default=10, ge=1, le=100)
    reasoning: Optional[str] = None


class TopicQueries(BaseModel):
    """Targeted search queries for a low-confidence topic."""

    topic: str
    queries: List[str] = Field(default_factory=list)


class SearcherRetryOutput(BaseModel):
    """Expected structured output for targeted retry query generation."""

    targeted_queries: List[TopicQueries] = Field(default_factory=list)


class SummarizerOutput(BaseModel):
    """Expected structured output from Summarizer agent before enrichment."""

    relevance_score: float = Field(ge=0.0, le=1.0)
    key_findings: List[str] = Field(default_factory=list)
    methodology: str
    limitations: List[str] = Field(default_factory=list)
    datasets_used: List[str] = Field(default_factory=list)
    claims: List[Claim] = Field(default_factory=list)


class CriticContradictionOutput(BaseModel):
    """Intermediate contradiction representation returned by Critic LLM."""

    paper_a_id: str
    paper_b_id: str
    claim_a_text: str
    claim_b_text: str
    severity: Literal["high", "medium", "low"] = "medium"
    explanation: str


class CriticOutput(BaseModel):
    """Expected structured output from Critic agent."""

    contradictions: List[CriticContradictionOutput] = Field(default_factory=list)
    low_confidence_topics: List[str] = Field(default_factory=list)
    critic_approved: bool
    confidence_score: float = Field(ge=0.0, le=1.0)
    critique_summary: str
