"""Critic agent: detect contradictions and assess topic coverage."""

from __future__ import annotations

import json
import logging
import re
from itertools import combinations
from typing import Any, Dict, List

from tenacity import retry, stop_after_attempt, wait_exponential

from src.config import CRITIC_APPROVAL_MIN_CONFIDENCE, MAX_CRITIQUE_ITERATIONS, MIN_RELEVANCE_THRESHOLD
from src.graph.state import ResearchState
from src.models.llm_factory import get_llm
from src.models.parsing import parse_json_object
from src.models.prompts import CRITIC_PROMPT
from src.models.schemas import Claim, Contradiction, CriticOutput, PaperSummary
from src.utils.errors import classify_error
from src.utils.metrics import initialize_run_metrics, set_approval_reason

logger = logging.getLogger(__name__)


def _normalize_summaries(items: List[Any]) -> List[PaperSummary]:
    output: List[PaperSummary] = []
    for item in items:
        if isinstance(item, PaperSummary):
            output.append(item)
        else:
            output.append(PaperSummary.model_validate(item))
    return output


def _topic_matches(topic: str, summary: PaperSummary) -> bool:
    blob = " ".join(
        [summary.title, summary.methodology, " ".join(summary.key_findings), " ".join(summary.limitations)]
    ).lower()
    topic_tokens = [token for token in re.findall(r"[a-zA-Z0-9]+", topic.lower()) if len(token) > 2]
    if not topic_tokens:
        return False
    overlap = sum(1 for token in topic_tokens if token in blob)
    return overlap >= max(1, min(2, len(topic_tokens) // 2))


def _assess_coverage(subtopics: List[str], summaries: List[PaperSummary]) -> List[str]:
    low_confidence_topics: List[str] = []
    threshold = max(MIN_RELEVANCE_THRESHOLD, 0.7)

    for topic in subtopics:
        relevant = [
            summary
            for summary in summaries
            if summary.relevance_score >= threshold and _topic_matches(topic, summary)
        ]
        if len(relevant) < 2:
            low_confidence_topics.append(topic)

    return low_confidence_topics


def _value_delta(c1: Claim, c2: Claim) -> float:
    values_1 = [c1.value] if c1.value is not None else list(c1.value_candidates)
    values_2 = [c2.value] if c2.value is not None else list(c2.value_candidates)
    if not values_1 or not values_2:
        return 0.0

    max_delta = 0.0
    for value_1 in values_1:
        for value_2 in values_2:
            diff = abs(value_1 - value_2)
            # If values are ratios, normalize to percentage points.
            if max(abs(value_1), abs(value_2)) <= 1.0:
                diff *= 100
            max_delta = max(max_delta, diff)
    return max_delta


def _detect_contradictions(summaries: List[PaperSummary]) -> List[Contradiction]:
    contradictions: List[Contradiction] = []

    for summary_a, summary_b in combinations(summaries, 2):
        for claim_a in summary_a.claims:
            for claim_b in summary_b.claims:
                if not claim_a.metric or not claim_b.metric:
                    continue
                if not claim_a.dataset or not claim_b.dataset:
                    continue
                if claim_a.metric.lower() != claim_b.metric.lower():
                    continue
                if claim_a.dataset.lower() != claim_b.dataset.lower():
                    continue
                values_a = [claim_a.value] if claim_a.value is not None else list(claim_a.value_candidates)
                values_b = [claim_b.value] if claim_b.value is not None else list(claim_b.value_candidates)
                if not values_a or not values_b:
                    continue

                delta = _value_delta(claim_a, claim_b)
                if delta < 5:
                    continue

                severity = "medium"
                if delta > 10:
                    severity = "high"
                elif delta < 7:
                    severity = "low"

                contradictions.append(
                    Contradiction(
                        paper_a_id=summary_a.paper_id,
                        paper_b_id=summary_b.paper_id,
                        claim_a=claim_a,
                        claim_b=claim_b,
                        severity=severity,
                        explanation=(
                            f"Both papers report {claim_a.metric} on {claim_a.dataset} but differ by {delta:.2f} points."
                        ),
                    )
                )

    return contradictions


def _compute_confidence(
    subtopics: List[str],
    low_confidence_topics: List[str],
    summaries: List[PaperSummary],
    contradictions: List[Contradiction],
) -> float:
    topic_coverage = 1.0
    if subtopics:
        topic_coverage = max(0.0, 1.0 - (len(low_confidence_topics) / len(subtopics)))

    volume_bonus = min(0.2, len(summaries) / 30)
    contradiction_penalty = min(0.25, len(contradictions) * 0.05)

    score = 0.6 * topic_coverage + 0.2 + volume_bonus - contradiction_penalty
    return float(max(0.0, min(1.0, score)))


def _find_claim(summary: PaperSummary, text: str) -> Claim:
    wanted = text.lower().strip()
    for claim in summary.claims:
        if wanted and wanted in claim.text.lower():
            return claim
    if summary.claims:
        return summary.claims[0]
    return Claim(text=text, confidence="low")


def _convert_llm_contradictions(
    llm_output: CriticOutput,
    summaries_by_id: Dict[str, PaperSummary],
) -> List[Contradiction]:
    converted: List[Contradiction] = []

    for item in llm_output.contradictions:
        summary_a = summaries_by_id.get(item.paper_a_id)
        summary_b = summaries_by_id.get(item.paper_b_id)

        claim_a = _find_claim(summary_a, item.claim_a_text) if summary_a else Claim(text=item.claim_a_text)
        claim_b = _find_claim(summary_b, item.claim_b_text) if summary_b else Claim(text=item.claim_b_text)

        converted.append(
            Contradiction(
                paper_a_id=item.paper_a_id,
                paper_b_id=item.paper_b_id,
                claim_a=claim_a,
                claim_b=claim_b,
                severity=item.severity,
                explanation=item.explanation,
            )
        )

    return converted


@retry(stop=stop_after_attempt(2), wait=wait_exponential(multiplier=1, min=1, max=8), reraise=True)
async def _call_critic_llm(prompt: str) -> CriticOutput:
    llm = get_llm(json_mode=True)
    result = await llm.ainvoke(prompt)
    parsed = parse_json_object(getattr(result, "content", "{}"))
    return CriticOutput.model_validate(parsed)


async def critic_node(state: ResearchState) -> Dict[str, Any]:
    """Assess summary quality and decide routing for the next graph step."""
    current_iteration = state.get("critique_iterations", 0)
    next_iteration = current_iteration + 1
    logger.info("[Critic] Starting iteration=%s", next_iteration)
    run_metrics = initialize_run_metrics(state.get("run_metrics"), research_question=state.get("research_question", ""))
    error_details = list(state.get("error_details") or [])

    subtopics = state.get("subtopics") or []
    summaries = _normalize_summaries(state.get("summaries") or [])
    summaries_by_id = {summary.paper_id: summary for summary in summaries}

    contradictions: List[Contradiction]
    low_confidence_topics: List[str]
    confidence_score: float
    critique_summary: str

    if summaries:
        try:
            prompt = CRITIC_PROMPT.format(
                research_question=state.get("research_question", ""),
                subtopics=json.dumps(subtopics, ensure_ascii=False),
                critique_iteration=next_iteration,
                summaries_json=json.dumps([s.model_dump(mode="json") for s in summaries], ensure_ascii=False, default=str),
            )
            llm_output = await _call_critic_llm(prompt)
            contradictions = _convert_llm_contradictions(llm_output, summaries_by_id)
            low_confidence_topics = llm_output.low_confidence_topics
            confidence_score = llm_output.confidence_score
            critique_summary = llm_output.critique_summary
        except Exception as exc:
            error_info = classify_error(exc, source="critic.llm")
            logger.warning("[Critic] LLM failed, using algorithmic fallback: %s", error_info)
            error_details.append(error_info)
            contradictions = _detect_contradictions(summaries)
            low_confidence_topics = _assess_coverage(subtopics, summaries)
            confidence_score = _compute_confidence(subtopics, low_confidence_topics, summaries, contradictions)
            critique_summary = "Fallback critic used based on heuristic contradiction and coverage analysis."
    else:
        contradictions = []
        low_confidence_topics = list(subtopics)
        confidence_score = 0.0
        critique_summary = "No summaries available yet."

    approved_by_quality = (
        bool(summaries)
        and not low_confidence_topics
        and confidence_score >= CRITIC_APPROVAL_MIN_CONFIDENCE
    )
    terminated_by_max_iter = next_iteration >= MAX_CRITIQUE_ITERATIONS
    critic_approved = approved_by_quality
    set_approval_reason(
        run_metrics,
        approved_by_quality=approved_by_quality,
        terminated_by_max_iter=terminated_by_max_iter,
        low_confidence_topics=low_confidence_topics,
        confidence_score=confidence_score,
    )

    logger.info(
        "[Critic] Done approved=%s quality_approved=%s terminated_by_max_iter=%s low_conf_topics=%s contradictions=%s confidence=%.2f",
        critic_approved,
        approved_by_quality,
        terminated_by_max_iter,
        len(low_confidence_topics),
        len(contradictions),
        confidence_score,
    )
    return {
        "contradictions": contradictions,
        "low_confidence_topics": low_confidence_topics,
        "critic_approved": critic_approved,
        "approved_by_quality": approved_by_quality,
        "terminated_by_max_iter": terminated_by_max_iter,
        "critique_iterations": next_iteration,
        "confidence_score": confidence_score,
        "critique_summary": critique_summary,
        "run_metrics": run_metrics,
        "error_details": error_details,
    }
