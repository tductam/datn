"""Streamlit dashboard for the multi-agent research synthesis system."""

from __future__ import annotations

import asyncio
import concurrent.futures
import logging
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[2]
project_root_str = str(PROJECT_ROOT)
if project_root_str not in sys.path:
    sys.path.insert(0, project_root_str)

from src.config import LOG_LEVEL, ensure_runtime_paths
from src.graph.workflow import build_graph
from src.models.schemas import Contradiction, DepthLevel, PaperSummary, ResearchConfig, Report

logging.basicConfig(level=LOG_LEVEL)
logger = logging.getLogger(__name__)

st.set_page_config(page_title="Research Agent", page_icon=":books:", layout="wide")

NODE_ORDER = ["planner", "searcher", "memory", "summarizer", "critic", "writer"]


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


def _normalize_report(item: Any) -> Report | None:
    if item is None:
        return None
    if isinstance(item, Report):
        return item
    return Report.model_validate(item)


def _init_graph():
    if "workflow_graph" not in st.session_state:
        ensure_runtime_paths()
        st.session_state.workflow_graph = build_graph()


def _run_async_safely(coro):
    """Run async workflow safely in environments with/without an active loop."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(lambda: asyncio.run(coro))
        return future.result()


def _merge_graph_update(final_state: Dict[str, Any], update: Dict[str, Any]) -> None:
    """Merge one LangGraph stream update into the accumulating final state."""
    for node_output in update.values():
        if isinstance(node_output, dict):
            final_state.update(node_output)


async def _run_workflow(
    state: Dict[str, Any],
    on_update: Callable[[Dict[str, Any], List[Dict[str, Any]], Dict[str, Any]], None] | None = None,
):
    graph = st.session_state.workflow_graph
    events: List[Dict[str, Any]] = []
    final_state: Dict[str, Any] = dict(state)

    async for update in graph.astream(state, stream_mode="updates"):
        events.append(update)
        _merge_graph_update(final_state, update)
        if on_update is not None:
            on_update(update, events, final_state)

    return final_state, events


def _summarize_value(value: Any) -> str:
    if isinstance(value, list):
        return f"list[{len(value)}]"
    if isinstance(value, dict):
        return f"dict[{len(value)} keys]"
    if isinstance(value, bool):
        return str(value)
    if value is None:
        return "None"
    if isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, str):
        compact = " ".join(value.split())
        return compact[:80] + ("..." if len(compact) > 80 else "")
    return type(value).__name__


def _summarize_node_output(output: Any) -> str:
    if not isinstance(output, dict):
        return _summarize_value(output)

    parts: List[str] = []
    for key, value in output.items():
        parts.append(f"{key}={_summarize_value(value)}")

    if len(parts) <= 6:
        return "; ".join(parts)
    return "; ".join(parts[:6]) + "; ..."


def _build_initial_state(question: str, config: ResearchConfig) -> Dict[str, Any]:
    return {
        "research_question": question,
        "config": config,
        "subtopics": [],
        "search_queries": [],
        "question_year_from": config.year_from,
        "question_year_to": None,
        "question_year_explicit": False,
        "question_year_strict": False,
        "question_year_source": "config_default",
        "raw_papers": [],
        "search_iterations": 0,
        "already_processed": [],
        "new_papers": [],
        "summaries": [],
        "contradictions": [],
        "low_confidence_topics": [],
        "critic_approved": False,
        "approved_by_quality": False,
        "terminated_by_max_iter": False,
        "critique_iterations": 0,
        "confidence_score": 0.0,
        "critique_summary": "",
        "final_report": None,
        "run_metrics": {},
        "error_details": [],
        "messages": [],
        "error": None,
    }


def _render_status(events: List[Dict[str, Any]]) -> None:
    st.subheader("Workflow Event Trace")
    if not events:
        st.info("No workflow events yet.")
        return

    seen_nodes: set[str] = set()
    for event in events:
        seen_nodes.update(event.keys())

    progress = len(seen_nodes.intersection(NODE_ORDER)) / len(NODE_ORDER)
    st.progress(progress, text=f"Completed nodes: {len(seen_nodes.intersection(NODE_ORDER))}/{len(NODE_ORDER)}")

    for idx, event in enumerate(events, start=1):
        for node_name, node_output in event.items():
            details = _summarize_node_output(node_output)
            st.write(f"{idx}. {node_name}: {details}")


def _build_live_node_summary(events: List[Dict[str, Any]]) -> str:
    run_counts = {node: 0 for node in NODE_ORDER}
    for event in events:
        for node_name in event:
            if node_name in run_counts:
                run_counts[node_name] += 1

    lines: List[str] = []
    for node_name in NODE_ORDER:
        count = run_counts[node_name]
        if count == 0:
            lines.append(f"- {node_name}: pending")
        elif count == 1:
            lines.append(f"- {node_name}: completed")
        else:
            lines.append(f"- {node_name}: completed ({count} runs)")

    return "\n".join(lines)


def _build_live_event_log(events: List[Dict[str, Any]], max_lines: int = 12) -> str:
    lines: List[str] = []
    for idx, event in enumerate(events, start=1):
        for node_name, node_output in event.items():
            lines.append(f"{idx}. {node_name}: {_summarize_node_output(node_output)}")

    return "\n".join(lines[-max_lines:])


def _render_report(report: Report | None) -> None:
    st.subheader("Final Report")
    if report is None:
        st.warning("No report generated.")
        return

    st.markdown(report.raw_markdown)
    st.download_button(
        label="Download Markdown",
        data=report.raw_markdown,
        file_name="research_synthesis_report.md",
        mime="text/markdown",
        use_container_width=True,
    )


def _render_papers_and_contradictions(state: Dict[str, Any]) -> None:
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Paper Summaries")
        summaries = _normalize_summaries(state.get("summaries") or [])
        if not summaries:
            st.info("No summaries available.")
        for summary in sorted(summaries, key=lambda s: s.relevance_score, reverse=True):
            st.markdown(
                f"**{summary.title}**  \n"
                f"Relevance: `{summary.relevance_score:.2f}`  \n"
                f"Paper ID: `{summary.paper_id}`"
            )

    with col2:
        st.subheader("Contradictions")
        contradictions = _normalize_contradictions(state.get("contradictions") or [])
        if not contradictions:
            st.success("No major contradictions detected.")
        for contradiction in contradictions:
            st.error(
                f"{contradiction.paper_a_id} vs {contradiction.paper_b_id} ({contradiction.severity})\n"
                f"{contradiction.explanation}"
            )


def main() -> None:
    _init_graph()

    st.title("Multi-Agent Research Synthesis")
    st.caption("Planner → Searcher → Memory → Summarizer → Critic → Writer")

    with st.sidebar:
        st.header("Configuration")
        depth = st.selectbox(
            "Depth",
            options=[level.value for level in DepthLevel],
            index=1,
        )
        max_papers = st.slider("Max papers", min_value=5, max_value=50, value=15, step=1)
        year_from = st.slider("Year from", min_value=2000, max_value=2030, value=2022, step=1)

    question = st.text_area(
        "Research question",
        value="What are the limitations of RAG systems in multi-hop reasoning?",
        height=120,
    )

    if st.button("Run Research Workflow", type="primary", use_container_width=True):
        config = ResearchConfig(
            depth=DepthLevel(depth),
            max_papers=max_papers,
            year_from=year_from,
        )
        initial_state = _build_initial_state(question, config)

        st.subheader("Live Agent Progress")
        live_progress_bar = st.progress(0.0, text="Starting workflow...")
        live_node_status = st.empty()
        live_event_status = st.empty()
        seen_nodes: set[str] = set()

        def _on_workflow_update(
            update: Dict[str, Any],
            events: List[Dict[str, Any]],
            _: Dict[str, Any],
        ) -> None:
            seen_nodes.update(node_name for node_name in update if node_name in NODE_ORDER)
            completed_nodes = len(seen_nodes)
            latest_nodes = ", ".join(update.keys())
            live_progress_bar.progress(
                completed_nodes / len(NODE_ORDER),
                text=f"Completed nodes: {completed_nodes}/{len(NODE_ORDER)} | Latest: {latest_nodes}",
            )
            live_node_status.markdown(_build_live_node_summary(events))
            live_event_status.code(_build_live_event_log(events), language="text")

        with st.spinner("Running multi-agent workflow..."):
            final_state, events = _run_async_safely(_run_workflow(initial_state, on_update=_on_workflow_update))

        completed_nodes = len({node for event in events for node in event if node in NODE_ORDER})
        if completed_nodes >= len(NODE_ORDER):
            live_progress_bar.progress(1.0, text="Workflow completed")
        else:
            live_progress_bar.progress(
                completed_nodes / len(NODE_ORDER),
                text=f"Workflow stopped early at {completed_nodes}/{len(NODE_ORDER)} nodes",
            )
        live_node_status.markdown(_build_live_node_summary(events))
        if events:
            live_event_status.code(_build_live_event_log(events, max_lines=20), language="text")

        _render_status(events)
        _render_papers_and_contradictions(final_state)
        _render_report(_normalize_report(final_state.get("final_report")))

        if final_state.get("error"):
            st.warning(f"Workflow warning: {final_state['error']}")


if __name__ == "__main__":
    main()
