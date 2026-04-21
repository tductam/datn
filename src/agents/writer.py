"""Writer agent: synthesize final report from validated summaries."""

from __future__ import annotations

import json
import logging
import re
from datetime import datetime
from typing import Any, Dict, List

from src.config import MIN_RELEVANCE_THRESHOLD
from src.graph.state import ResearchState
from src.models.llm_factory import get_llm
from src.models.prompts import WRITER_PROMPT
from src.models.schemas import Contradiction, PaperSummary, Report

logger = logging.getLogger(__name__)


def _normalize_summaries(items: List[Any]) -> List[PaperSummary]:
    output: List[PaperSummary] = []
    for item in items:
        if isinstance(item, PaperSummary):
            output.append(item)
        else:
            output.append(PaperSummary.model_validate(item))
    return output


def _normalize_contradictions(items: List[Any]) -> List[Contradiction]:
    output: List[Contradiction] = []
    for item in items:
        if isinstance(item, Contradiction):
            output.append(item)
        else:
            output.append(Contradiction.model_validate(item))
    return output


def _derive_key_findings(summaries: List[PaperSummary], max_items: int = 5) -> List[str]:
    findings: List[str] = []
    seen: set[str] = set()

    for summary in sorted(summaries, key=lambda s: s.relevance_score, reverse=True):
        for finding in summary.key_findings:
            clean = finding.strip()
            if not clean or clean in seen:
                continue
            seen.add(clean)
            findings.append(clean)
            if len(findings) >= max_items:
                return findings

    return findings


def _select_reporting_summaries(summaries: List[PaperSummary]) -> List[PaperSummary]:
    if not summaries:
        return []

    threshold = max(0.5, MIN_RELEVANCE_THRESHOLD)
    selected = [summary for summary in summaries if summary.relevance_score >= threshold]
    if selected:
        return sorted(selected, key=lambda s: s.relevance_score, reverse=True)

    # If all scores are low, keep only the single strongest paper and force explicit limitation handling.
    return sorted(summaries, key=lambda s: s.relevance_score, reverse=True)[:1]


def _derive_research_gaps(state: ResearchState, summaries: List[PaperSummary]) -> List[str]:
    gaps = list(state.get("low_confidence_topics") or [])
    if gaps:
        return gaps[:3]

    limitation_stats: dict[str, dict[str, Any]] = {}
    for summary in summaries:
        for limitation in summary.limitations:
            clean = " ".join(limitation.split()).strip()
            if not clean:
                continue

            key = clean.lower()
            if key not in limitation_stats:
                limitation_stats[key] = {"text": clean, "count": 0}
            limitation_stats[key]["count"] += 1

    shared_limitations = [
        item["text"]
        for item in sorted(
            limitation_stats.values(),
            key=lambda item: item["count"],
            reverse=True,
        )
        if item["count"] >= 2
    ]

    if shared_limitations:
        return shared_limitations[:3]

    if len(summaries) <= 2:
        return [
            "Current evidence is concentrated in a small number of papers, limiting cross-study generalization.",
            "More benchmark diversity is needed to validate findings across different real-world settings.",
            "The literature lacks standardized evaluation protocols for direct comparison across methods.",
        ]

    return [
        "Cross-paper agreement is limited for several subtopics, indicating uneven evidence depth.",
        "Dataset diversity remains narrow, which can limit external validity of reported improvements.",
        "Future work should report standardized metrics and ablations for better reproducibility.",
    ]


def _extract_section(markdown: str, heading: str) -> str:
    pattern = rf"## {re.escape(heading)}\s*(.*?)(?=\n## |\Z)"
    match = re.search(pattern, markdown, flags=re.DOTALL)
    if not match:
        return ""
    return match.group(1).strip()


def _build_bibliography_table(summaries: List[PaperSummary]) -> str:
    lines = [
        "| # | Paper | Year | Key Contribution | Relevance |",
        "|---|-------|------|------------------|-----------|",
    ]

    for idx, summary in enumerate(sorted(summaries, key=lambda s: s.relevance_score, reverse=True), start=1):
        contribution = summary.key_findings[0] if summary.key_findings else "N/A"
        clean_title = summary.title.replace("|", " ")
        clean_contribution = contribution.replace("|", " ")
        year = summary.year if summary.year is not None else summary.processed_at.year
        lines.append(
            f"| {idx} | {clean_title} | {year} | {clean_contribution[:80]} | {int(summary.relevance_score * 100)}% |"
        )

    return "\n".join(lines)


def _upsert_annotated_bibliography(markdown: str, summaries: List[PaperSummary]) -> str:
    section = "## Annotated Bibliography\n" + _build_bibliography_table(summaries)
    pattern = r"## Annotated Bibliography\s*(.*?)(?=\n## |\Z)"

    if re.search(pattern, markdown, flags=re.DOTALL):
        return re.sub(pattern, section, markdown, flags=re.DOTALL)

    if "## Methodology Note" in markdown:
        return markdown.replace("## Methodology Note", f"{section}\n\n## Methodology Note")

    return markdown.rstrip() + "\n\n" + section


def _build_fallback_markdown(
    research_question: str,
    subtopics: List[str],
    summaries: List[PaperSummary],
    contradictions: List[Contradiction],
    confidence_score: float,
) -> str:
    now = datetime.now().strftime("%Y-%m-%d")
    key_findings = _derive_key_findings(summaries, max_items=3)
    gaps = _derive_research_gaps({"low_confidence_topics": []}, summaries)

    if key_findings:
        executive_summary = (
            f"This synthesis reviewed {len(summaries)} papers on '{research_question}' and identified "
            f"{len(key_findings)} high-signal findings across {len(subtopics) if subtopics else 'multiple'} subtopics. "
            f"Overall confidence is {confidence_score:.2f}, with strongest evidence around: {key_findings[0]}."
        )
    else:
        executive_summary = (
            f"This synthesis reviewed {len(summaries)} papers on '{research_question}', but the extracted evidence "
            "is currently insufficient to form high-confidence findings."
        )

    lines: List[str] = []
    lines.append("# Research Synthesis Report")
    lines.append(f"**Question:** {research_question}")
    lines.append(
        f"**Generated:** {now} | **Papers analyzed:** {len(summaries)} | **Confidence:** {confidence_score:.2f}"
    )
    lines.append("")
    lines.append("## Executive Summary")
    lines.append(executive_summary)

    lines.append("")
    lines.append("## Key Findings")
    if key_findings:
        for idx, finding in enumerate(key_findings, start=1):
            lines.append(f"### {idx}. Finding {idx}")
            lines.append(finding)
            lines.append("")
    else:
        lines.append("No high-confidence findings were extracted.")

    lines.append("## Contradictions & Debates")
    if contradictions:
        for contradiction in contradictions:
            lines.append(
                f"- **{contradiction.claim_a.metric or 'Metric disagreement'}:** {contradiction.claim_a.text} vs {contradiction.claim_b.text}. {contradiction.explanation}"
            )
    else:
        lines.append("No significant contradictions were found among the analyzed papers.")

    lines.append("")
    lines.append("## Research Gaps")
    if gaps:
        for gap in gaps:
            lines.append(f"- {gap}")
    else:
        lines.append("- Broader multilingual evaluations are underrepresented.")
        lines.append("- More standardized benchmark protocols are needed.")

    lines.append("")
    lines.append("## Annotated Bibliography")
    lines.extend(_build_bibliography_table(summaries).splitlines())

    lines.append("")
    lines.append("## Methodology Note")
    lines.append(
        "This report was generated by an automated multi-agent research synthesis workflow with iterative critique and evidence coverage checks."
    )

    return "\n".join(lines).strip()


async def writer_node(state: ResearchState) -> Dict[str, Any]:
    """Generate final report in markdown and structured Report object."""
    logger.info("[Writer] Starting")

    research_question = state.get("research_question", "")
    subtopics = list(state.get("subtopics") or [])
    summaries = _normalize_summaries(state.get("summaries") or [])
    reporting_summaries = _select_reporting_summaries(summaries)

    contradictions = _normalize_contradictions(state.get("contradictions") or [])
    reporting_summary_ids = {summary.paper_id for summary in reporting_summaries}
    reporting_contradictions = [
        contradiction
        for contradiction in contradictions
        if contradiction.paper_a_id in reporting_summary_ids and contradiction.paper_b_id in reporting_summary_ids
    ]

    if not reporting_contradictions and contradictions:
        reporting_contradictions = contradictions

    confidence_score = float(state.get("confidence_score", 0.0))

    if not reporting_summaries:
        markdown = "# Research Synthesis Report\n\nNo summaries are available to generate a report."
    else:
        try:
            prompt = WRITER_PROMPT.format(
                research_question=research_question,
                total_papers=len(reporting_summaries),
                confidence_score=f"{confidence_score:.2f}",
                summaries_json=json.dumps(
                    [s.model_dump(mode="json") for s in reporting_summaries],
                    ensure_ascii=False,
                    default=str,
                ),
                contradictions_json=json.dumps(
                    [c.model_dump(mode="json") for c in reporting_contradictions],
                    ensure_ascii=False,
                    default=str,
                ),
            )
            llm = get_llm(json_mode=False)
            result = await llm.ainvoke(prompt)
            markdown = (getattr(result, "content", "") or "").strip()
            if not markdown:
                raise ValueError("Empty report from writer LLM")
        except Exception as exc:
            logger.warning("[Writer] LLM failed, using fallback report builder: %s", exc)
            markdown = _build_fallback_markdown(
                research_question=research_question,
                subtopics=subtopics,
                summaries=reporting_summaries,
                contradictions=reporting_contradictions,
                confidence_score=confidence_score,
            )

    markdown = _upsert_annotated_bibliography(markdown, reporting_summaries)

    key_findings = _derive_key_findings(reporting_summaries)
    research_gaps = _derive_research_gaps(state, reporting_summaries)
    executive_summary = _extract_section(markdown, "Executive Summary")

    report = Report(
        research_question=research_question,
        executive_summary=executive_summary or "Summary unavailable.",
        key_findings=key_findings,
        contradictions=reporting_contradictions,
        research_gaps=research_gaps,
        papers_analyzed=len(reporting_summaries),
        confidence_score=max(0.0, min(1.0, confidence_score)),
        raw_markdown=markdown,
    )

    logger.info("[Writer] Done papers=%s", report.papers_analyzed)
    return {"final_report": report}
