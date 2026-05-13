"""Build and compile the LangGraph StateGraph for the PR review workflow."""

from __future__ import annotations

import time
from functools import lru_cache
from typing import Any, Union

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send
from rich.console import Console

from graph.nodes import (
    aggregate_node,
    architecture_node,
    coding_standards_node,
    fetch_pr_node,
    format_output_node,
    security_node,
    validate_pr_node,
)
from graph.state import PRReviewState

_console = Console(stderr=True, highlight=False)


def _route_after_validate(state: PRReviewState) -> Union[list[Send], str]:
    """Conditional edge from validate_pr: abort on error, fan-out on success.

    Returns END (a string) on error so LangGraph short-circuits the workflow.
    Returns a list of Send() objects on success so each file is reviewed in parallel.

    validate_pr_node already classified files into reviewed_files / skipped_files /
    partial_files — this function reads those results to build Send() objects and
    print the filter summary to the console.
    """
    if state.get("error"):
        return END

    file_routing: dict[str, list[str]] = state.get("file_routing", {})
    sends: list[Send] = []
    for file in state.get("reviewed_files", []):
        nodes = file_routing.get(file.file_path, [])
        if not nodes:
            continue  # safety: shouldn't happen since validate_pr_node pre-filtered
        for node in nodes:
            sends.append(Send(node, {"current_file": file}))

    # Print filter summary — label width matches agent progress labels in base_agent.py.
    # To adjust which files are skipped, edit graph/file_filter.py.
    skipped = state.get("skipped_files", [])
    partial = state.get("partial_files", [])
    if skipped:
        _console.print(f"  [dim]⊘  {'skipped':<18}  {', '.join(skipped)}[/dim]")
    if partial:
        _console.print(f"  [dim]↓  {'arch + sec only':<18}  {', '.join(partial)}[/dim]")
    if skipped or partial:
        _console.print()

    if not sends:
        return "aggregate"

    return sends


def build_graph() -> Any:
    """Build and compile the PR review StateGraph.

    Workflow:
        fetch_pr → validate_pr → [parallel: coding | arch | security per file]
                 → aggregate → format_output → END

    Returns:
        A compiled LangGraph graph ready to invoke with graph.invoke({...}).
    """
    builder = StateGraph(PRReviewState)

    builder.add_node("fetch_pr", fetch_pr_node)
    builder.add_node("validate_pr", validate_pr_node)
    builder.add_node("coding_standards_review", coding_standards_node)
    builder.add_node("architecture_review", architecture_node)
    builder.add_node("security_review", security_node)
    builder.add_node("aggregate", aggregate_node)
    builder.add_node("format_output", format_output_node)

    builder.add_edge(START, "fetch_pr")
    builder.add_edge("fetch_pr", "validate_pr")

    builder.add_conditional_edges("validate_pr", _route_after_validate)

    builder.add_edge("coding_standards_review", "aggregate")
    builder.add_edge("architecture_review", "aggregate")
    builder.add_edge("security_review", "aggregate")

    builder.add_edge("aggregate", "format_output")
    builder.add_edge("format_output", END)

    return builder.compile()


@lru_cache(maxsize=1)
def get_graph() -> Any:
    """Return the compiled graph, building it on first call (cached for the process lifetime)."""
    return build_graph()


def build_initial_state(pr_url: str, output_targets: list[str]) -> dict:
    """Return a fresh initial state dict for a PR review workflow invocation.

    All fields that fetch_pr_node overwrites (pr_number, repo_full_name, pr_title,
    pr_body, files) are zeroed out here — the node is always the canonical source.
    Centralised so adding a new PRReviewState field only requires one edit.
    """
    return {
        "pr_url": pr_url,
        "pr_number": 0,
        "repo_full_name": "",
        "pr_title": "",
        "pr_body": "",
        "files": [],
        "reviewed_files": [],
        "skipped_files": [],
        "partial_files": [],
        "file_routing": {},
        "started_at": time.time(),
        "coding_findings": [],
        "architecture_findings": [],
        "security_findings": [],
        "all_findings": [],
        "file_reviews": [],
        "review": None,
        "output_targets": output_targets,
        "error": None,
    }
