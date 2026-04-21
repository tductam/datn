"""Planner agent: decompose question into subtopics and search queries."""

from __future__ import annotations

import logging
from typing import Any, Dict

from tenacity import retry, stop_after_attempt, wait_exponential

from src.graph.state import ResearchState
from src.models.llm_factory import get_llm
from src.models.parsing import parse_json_object
from src.models.prompts import PLANNER_PROMPT
from src.models.schemas import PlannerOutput, ResearchConfig

logger = logging.getLogger(__name__)


def _build_fallback_plan(question: str, config: ResearchConfig) -> PlannerOutput:
    depth_to_query_count = {
        "quick": 4,
        "standard": 6,
        "comprehensive": 8,
    }
    query_count = depth_to_query_count.get(config.depth.value, 6)

    root = question.strip(" ?")
    subtopics = [
        f"Foundational concepts related to {root}",
        f"Core technical challenges in {root}",
        f"Evaluation benchmarks and metrics for {root}",
        f"Current solutions and open limitations in {root}",
    ][:5]

    queries = [
        f"{root} survey {config.year_from}",
        f"{root} limitations benchmark {config.year_from}",
        f"{root} state of the art {config.year_from}",
        f"{root} empirical evaluation",
        f"{root} failure cases",
        f"{root} mitigation methods",
        f"{root} comparative study",
        f"{root} systematic review",
    ][:query_count]

    return PlannerOutput(
        subtopics=subtopics,
        search_queries=queries,
        estimated_papers_needed=min(max(config.max_papers, 8), 30),
        reasoning="Fallback planning generated due to LLM unavailability.",
    )


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=1, max=8), reraise=True)
async def _call_planner_llm(prompt: str) -> PlannerOutput:
    llm = get_llm(json_mode=True)
    result = await llm.ainvoke(prompt)
    parsed = parse_json_object(getattr(result, "content", "{}"))
    return PlannerOutput.model_validate(parsed)


async def planner_node(state: ResearchState) -> Dict[str, Any]:
    """Generate subtopics and search queries from the research question."""
    logger.info("[Planner] Starting")

    raw_config = state.get("config")
    config = raw_config if isinstance(raw_config, ResearchConfig) else ResearchConfig.model_validate(raw_config or {})
    question = (state.get("research_question") or "").strip()

    if not question:
        logger.warning("[Planner] Missing research question")
        return {
            "subtopics": [],
            "search_queries": [],
            "error": "Research question is required.",
        }

    prompt = PLANNER_PROMPT.format(
        research_question=question,
        depth=config.depth.value,
        max_papers=config.max_papers,
        year_from=config.year_from,
    )

    error: str | None = None
    try:
        planner_output = await _call_planner_llm(prompt)
    except Exception as exc:
        logger.warning("[Planner] LLM failed, using fallback plan: %s", exc)
        planner_output = _build_fallback_plan(question, config)
        error = f"Planner fallback used: {exc}"

    logger.info(
        "[Planner] Done subtopics=%s queries=%s",
        len(planner_output.subtopics),
        len(planner_output.search_queries),
    )
    return {
        "subtopics": planner_output.subtopics,
        "search_queries": planner_output.search_queries,
        "search_iterations": state.get("search_iterations", 0),
        "critique_iterations": state.get("critique_iterations", 0),
        "error": error,
    }
