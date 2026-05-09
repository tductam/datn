"""Writer agent: synthesize final report from validated summaries."""

from __future__ import annotations

import json
import logging
import re
from datetime import datetime
from typing import Any, Dict, List

from src.config import METRICS_PATH, MIN_RELEVANCE_THRESHOLD
from src.graph.state import ResearchState
from src.models.llm_factory import get_llm
from src.models.prompts import WRITER_PROMPT
from src.models.schemas import Contradiction, PaperSummary, Report
from src.utils.errors import classify_error
from src.utils.metrics import finalize_and_persist_metrics, initialize_run_metrics
from src.utils.temporal import is_year_in_scope

logger = logging.getLogger(__name__)

_VIETNAMESE_CHAR_PATTERN = re.compile(
    r"[àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩ"
    r"òóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ]"
)


def _detect_report_language(research_question: str) -> str:
    question = (research_question or "").strip()
    lower_question = question.lower()

    if _VIETNAMESE_CHAR_PATTERN.search(lower_question):
        return "Vietnamese"
    if re.search(r"[\u4e00-\u9fff]", question):
        return "Chinese"
    if re.search(r"[\u3040-\u30ff]", question):
        return "Japanese"
    if re.search(r"[\uac00-\ud7a3]", question):
        return "Korean"
    if re.search(r"[\u0400-\u04ff]", question):
        return "Russian"
    if re.search(r"[\u0600-\u06ff]", question):
        return "Arabic"

    return "English"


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


def _extract_section(markdown: str, headings: List[str]) -> str:
    for heading in headings:
        pattern = rf"## {re.escape(heading)}\s*(.*?)(?=\n## |\Z)"
        match = re.search(pattern, markdown, flags=re.DOTALL)
        if match:
            return match.group(1).strip()
    return ""


def _extract_first_h2_section(markdown: str) -> str:
    match = re.search(r"## [^\n]+\s*(.*?)(?=\n## |\Z)", markdown, flags=re.DOTALL)
    if not match:
        return ""
    return match.group(1).strip()


def _build_bibliography_table(summaries: List[PaperSummary], report_language: str) -> str:
    if report_language == "Vietnamese":
        lines = [
            "| # | Bài báo | Năm | Đóng góp chính | Độ liên quan |",
            "|---|---------|-----|----------------|--------------|",
        ]
        default_contribution = "Không có"
    else:
        lines = [
            "| # | Paper | Year | Key Contribution | Relevance |",
            "|---|-------|------|------------------|-----------|",
        ]
        default_contribution = "N/A"

    for idx, summary in enumerate(sorted(summaries, key=lambda s: s.relevance_score, reverse=True), start=1):
        contribution = summary.key_findings[0] if summary.key_findings else default_contribution
        clean_title = summary.title.replace("|", " ")
        clean_contribution = contribution.replace("|", " ")
        year = summary.year if summary.year is not None else summary.processed_at.year
        lines.append(
            f"| {idx} | {clean_title} | {year} | {clean_contribution[:80]} | {int(summary.relevance_score * 100)}% |"
        )

    return "\n".join(lines)


def _compute_temporal_scope(
    summaries: List[PaperSummary],
    *,
    year_from: int | None,
    year_to: int | None,
    explicit: bool,
) -> Dict[str, Any]:
    in_scope: List[str] = []
    out_of_scope: List[str] = []
    for summary in summaries:
        summary_year = summary.year if summary.year is not None else summary.processed_at.year
        if is_year_in_scope(summary_year, year_from, year_to):
            in_scope.append(summary.paper_id)
        else:
            out_of_scope.append(summary.paper_id)

    return {
        "explicit": explicit,
        "year_from": year_from,
        "year_to": year_to,
        "in_scope_count": len(in_scope),
        "out_of_scope_count": len(out_of_scope),
        "out_of_scope_ids": out_of_scope,
    }


def _build_quality_notice(
    *,
    approved_by_quality: bool,
    terminated_by_max_iter: bool,
    confidence_score: float,
    low_confidence_topics: List[str],
    report_language: str,
) -> str:
    if report_language == "Vietnamese":
        lines = ["## Ghi chú chất lượng bằng chứng"]
        if approved_by_quality:
            lines.append("- Trạng thái phê duyệt: Đạt ngưỡng chất lượng.")
        elif terminated_by_max_iter:
            lines.append("- Trạng thái phê duyệt: Dừng do đạt giới hạn số vòng lặp (không phải phê duyệt theo chất lượng).")
        else:
            lines.append("- Trạng thái phê duyệt: Chưa đạt ngưỡng chất lượng.")
        lines.append(f"- Độ tin cậy hiện tại: {confidence_score:.2f}.")
        if low_confidence_topics:
            lines.append("- Chủ đề còn thiếu bằng chứng:")
            lines.extend([f"  - {topic}" for topic in low_confidence_topics])
        else:
            lines.append("- Không còn chủ đề bị đánh dấu thiếu bằng chứng theo Critic.")
        return "\n".join(lines)

    lines = ["## Evidence Quality Notice"]
    if approved_by_quality:
        lines.append("- Approval status: Quality threshold satisfied.")
    elif terminated_by_max_iter:
        lines.append("- Approval status: Terminated due to max iterations (not quality approval).")
    else:
        lines.append("- Approval status: Quality threshold not satisfied.")
    lines.append(f"- Current confidence score: {confidence_score:.2f}.")
    if low_confidence_topics:
        lines.append("- Topics still lacking evidence:")
        lines.extend([f"  - {topic}" for topic in low_confidence_topics])
    else:
        lines.append("- No remaining low-confidence topics flagged by Critic.")
    return "\n".join(lines)


def _build_temporal_scope_notice(scope: Dict[str, Any], report_language: str) -> str:
    year_from = scope.get("year_from")
    year_to = scope.get("year_to")
    if year_from is not None and year_to is not None:
        target = f"{year_from}–{year_to}"
    elif year_from is not None:
        target = f">= {year_from}"
    elif year_to is not None:
        target = f"<= {year_to}"
    else:
        target = "No explicit constraint"

    if report_language == "Vietnamese":
        lines = [
            "## Phạm vi thời gian bằng chứng",
            f"- Mục tiêu năm: {target}",
            f"- Số bài trong phạm vi: {scope.get('in_scope_count', 0)}",
            f"- Số bài ngoài phạm vi: {scope.get('out_of_scope_count', 0)}",
        ]
        if scope.get("out_of_scope_ids"):
            lines.append("- IDs ngoài phạm vi: " + ", ".join(scope["out_of_scope_ids"][:10]))
        return "\n".join(lines)

    lines = [
        "## Temporal Scope Coverage",
        f"- Target years: {target}",
        f"- In-scope papers: {scope.get('in_scope_count', 0)}",
        f"- Out-of-scope papers: {scope.get('out_of_scope_count', 0)}",
    ]
    if scope.get("out_of_scope_ids"):
        lines.append("- Out-of-scope IDs: " + ", ".join(scope["out_of_scope_ids"][:10]))
    return "\n".join(lines)


def _upsert_annotated_bibliography(
    markdown: str,
    summaries: List[PaperSummary],
    report_language: str,
) -> str:
    if report_language == "Vietnamese":
        bibliography_headings = ["Tài liệu tham khảo chú giải", "Annotated Bibliography"]
        methodology_headings = ["Ghi chú phương pháp", "Methodology Note"]
    else:
        bibliography_headings = ["Annotated Bibliography", "Tài liệu tham khảo chú giải"]
        methodology_headings = ["Methodology Note", "Ghi chú phương pháp"]

    section = f"## {bibliography_headings[0]}\n" + _build_bibliography_table(summaries, report_language)

    for heading in bibliography_headings:
        pattern = rf"## {re.escape(heading)}\s*(.*?)(?=\n## |\Z)"
        if re.search(pattern, markdown, flags=re.DOTALL):
            return re.sub(pattern, section, markdown, count=1, flags=re.DOTALL)

    for heading in methodology_headings:
        anchor = f"## {heading}"
        if anchor in markdown:
            return markdown.replace(anchor, f"{section}\n\n{anchor}", 1)

    return markdown.rstrip() + "\n\n" + section


def _upsert_section(markdown: str, heading: str, body: str, anchors: List[str]) -> str:
    pattern = rf"## {re.escape(heading)}\s*(.*?)(?=\n## |\Z)"
    section = f"## {heading}\n{body.strip()}"
    if re.search(pattern, markdown, flags=re.DOTALL):
        return re.sub(pattern, section, markdown, count=1, flags=re.DOTALL)

    for anchor in anchors:
        anchor_text = f"## {anchor}"
        if anchor_text in markdown:
            return markdown.replace(anchor_text, f"{section}\n\n{anchor_text}", 1)

    return markdown.rstrip() + "\n\n" + section


def _build_fallback_markdown(
    research_question: str,
    subtopics: List[str],
    summaries: List[PaperSummary],
    contradictions: List[Contradiction],
    confidence_score: float,
    report_language: str,
    quality_notice: str,
    temporal_scope_notice: str,
) -> str:
    now = datetime.now().strftime("%Y-%m-%d")
    key_findings = _derive_key_findings(summaries, max_items=3)
    gaps = _derive_research_gaps({"low_confidence_topics": []}, summaries)

    if report_language == "Vietnamese":
        if key_findings:
            executive_summary = (
                f"Bản tổng hợp này đã xem xét {len(summaries)} bài báo cho câu hỏi '{research_question}' và xác định "
                f"{len(key_findings)} phát hiện quan trọng trên {len(subtopics) if subtopics else 'nhiều'} tiểu chủ đề. "
                f"Độ tin cậy tổng thể là {confidence_score:.2f}, với bằng chứng mạnh nhất xoay quanh: {key_findings[0]}."
            )
        else:
            executive_summary = (
                f"Bản tổng hợp này đã xem xét {len(summaries)} bài báo cho câu hỏi '{research_question}', "
                "nhưng bằng chứng hiện tại chưa đủ để kết luận với độ tin cậy cao."
            )

        lines_vi: List[str] = []
        lines_vi.append("# Báo cáo Tổng hợp Nghiên cứu")
        lines_vi.append(f"**Câu hỏi:** {research_question}")
        lines_vi.append(
            f"**Tạo lúc:** {now} | **Số bài phân tích:** {len(summaries)} | **Độ tin cậy:** {confidence_score:.2f}"
        )
        lines_vi.append("")
        lines_vi.append("## Tóm tắt điều hành")
        lines_vi.append(executive_summary)

        lines_vi.append("")
        lines_vi.append("## Phát hiện chính")
        if key_findings:
            for idx, finding in enumerate(key_findings, start=1):
                lines_vi.append(f"### {idx}. Phát hiện {idx}")
                lines_vi.append(finding)
                lines_vi.append("")
        else:
            lines_vi.append("Không trích xuất được phát hiện có độ tin cậy cao.")

        lines_vi.append("## Mâu thuẫn & Tranh luận")
        if contradictions:
            for contradiction in contradictions:
                lines_vi.append(
                    f"- **{contradiction.claim_a.metric or 'Bất đồng chỉ số'}:** {contradiction.claim_a.text} vs {contradiction.claim_b.text}. {contradiction.explanation}"
                )
        else:
            lines_vi.append("Không phát hiện mâu thuẫn đáng kể giữa các bài báo đã phân tích.")

        lines_vi.append("")
        lines_vi.extend(quality_notice.splitlines())
        lines_vi.append("")
        lines_vi.extend(temporal_scope_notice.splitlines())
        lines_vi.append("")

        lines_vi.append("")
        lines_vi.append("## Khoảng trống nghiên cứu")
        if gaps:
            for gap in gaps:
                lines_vi.append(f"- {gap}")
        else:
            lines_vi.append("- Đánh giá đa ngữ vẫn còn hạn chế.")
            lines_vi.append("- Cần chuẩn hóa giao thức benchmark để so sánh công bằng hơn.")

        lines_vi.append("")
        lines_vi.append("## Tài liệu tham khảo chú giải")
        lines_vi.extend(_build_bibliography_table(summaries, report_language).splitlines())

        lines_vi.append("")
        lines_vi.append("## Ghi chú phương pháp")
        lines_vi.append(
            "Báo cáo này được tạo bởi quy trình tổng hợp nghiên cứu đa tác tử với vòng lặp phê bình và kiểm tra độ bao phủ bằng chứng."
        )

        return "\n".join(lines_vi).strip()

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
    lines.extend(quality_notice.splitlines())
    lines.append("")
    lines.extend(temporal_scope_notice.splitlines())
    lines.append("")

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
    lines.extend(_build_bibliography_table(summaries, report_language).splitlines())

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
    run_metrics = initialize_run_metrics(state.get("run_metrics"), research_question=research_question)
    error_details = list(state.get("error_details") or [])
    report_language = _detect_report_language(research_question)
    subtopics = list(state.get("subtopics") or [])
    summaries = _normalize_summaries(state.get("summaries") or [])
    reporting_summaries = _select_reporting_summaries(summaries)
    approved_by_quality = bool(state.get("approved_by_quality"))
    terminated_by_max_iter = bool(state.get("terminated_by_max_iter"))
    low_confidence_topics = list(state.get("low_confidence_topics") or [])
    question_year_from = state.get("question_year_from")
    question_year_to = state.get("question_year_to")
    question_year_explicit = bool(state.get("question_year_explicit"))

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
    temporal_scope = _compute_temporal_scope(
        reporting_summaries,
        year_from=question_year_from,
        year_to=question_year_to,
        explicit=question_year_explicit,
    )
    quality_notice = _build_quality_notice(
        approved_by_quality=approved_by_quality,
        terminated_by_max_iter=terminated_by_max_iter,
        confidence_score=confidence_score,
        low_confidence_topics=low_confidence_topics,
        report_language=report_language,
    )
    temporal_scope_notice = _build_temporal_scope_notice(temporal_scope, report_language)

    if not reporting_summaries:
        if report_language == "Vietnamese":
            markdown = "# Báo cáo Tổng hợp Nghiên cứu\n\nKhông có tóm tắt bài báo nào để tạo báo cáo."
        else:
            markdown = "# Research Synthesis Report\n\nNo summaries are available to generate a report."
    else:
        try:
            prompt = WRITER_PROMPT.format(
                research_question=research_question,
                report_language=report_language,
                total_papers=len(reporting_summaries),
                confidence_score=f"{confidence_score:.2f}",
                approval_mode="approved_by_quality" if approved_by_quality else "terminated_by_max_iter" if terminated_by_max_iter else "not_approved",
                low_confidence_topics_json=json.dumps(low_confidence_topics, ensure_ascii=False),
                temporal_scope_json=json.dumps(temporal_scope, ensure_ascii=False),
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
            error_info = classify_error(exc, source="writer.llm")
            logger.warning("[Writer] LLM failed, using fallback report builder: %s", error_info)
            error_details.append(error_info)
            markdown = _build_fallback_markdown(
                research_question=research_question,
                subtopics=subtopics,
                summaries=reporting_summaries,
                contradictions=reporting_contradictions,
                confidence_score=confidence_score,
                report_language=report_language,
                quality_notice=quality_notice,
                temporal_scope_notice=temporal_scope_notice,
            )

    markdown = _upsert_annotated_bibliography(markdown, reporting_summaries, report_language)
    if report_language == "Vietnamese":
        markdown = _upsert_section(
            markdown,
            heading="Ghi chú chất lượng bằng chứng",
            body="\n".join(quality_notice.splitlines()[1:]),
            anchors=["Khoảng trống nghiên cứu", "Ghi chú phương pháp", "Methodology Note"],
        )
        markdown = _upsert_section(
            markdown,
            heading="Phạm vi thời gian bằng chứng",
            body="\n".join(temporal_scope_notice.splitlines()[1:]),
            anchors=["Khoảng trống nghiên cứu", "Ghi chú phương pháp", "Methodology Note"],
        )
    else:
        markdown = _upsert_section(
            markdown,
            heading="Evidence Quality Notice",
            body="\n".join(quality_notice.splitlines()[1:]),
            anchors=["Research Gaps", "Methodology Note", "Ghi chú phương pháp"],
        )
        markdown = _upsert_section(
            markdown,
            heading="Temporal Scope Coverage",
            body="\n".join(temporal_scope_notice.splitlines()[1:]),
            anchors=["Research Gaps", "Methodology Note", "Ghi chú phương pháp"],
        )

    key_findings = _derive_key_findings(reporting_summaries)
    research_gaps = _derive_research_gaps(state, reporting_summaries)
    if report_language == "Vietnamese":
        executive_summary_headings = ["Tóm tắt điều hành", "Executive Summary"]
        summary_unavailable = "Không trích xuất được phần tóm tắt."
    else:
        executive_summary_headings = ["Executive Summary", "Tóm tắt điều hành"]
        summary_unavailable = "Summary unavailable."

    executive_summary = _extract_section(markdown, executive_summary_headings) or _extract_first_h2_section(markdown)
    finalized_metrics = finalize_and_persist_metrics(run_metrics, METRICS_PATH)

    report = Report(
        research_question=research_question,
        executive_summary=executive_summary or summary_unavailable,
        key_findings=key_findings,
        contradictions=reporting_contradictions,
        research_gaps=research_gaps,
        papers_analyzed=len(reporting_summaries),
        confidence_score=max(0.0, min(1.0, confidence_score)),
        temporal_scope=temporal_scope,
        run_metrics=finalized_metrics,
        raw_markdown=markdown,
    )

    logger.info(
        "[Writer] Done papers=%s in_scope=%s out_of_scope=%s metrics_path=%s",
        report.papers_analyzed,
        temporal_scope.get("in_scope_count"),
        temporal_scope.get("out_of_scope_count"),
        finalized_metrics.get("metrics_path"),
    )
    return {
        "final_report": report,
        "run_metrics": finalized_metrics,
        "error_details": error_details,
    }
