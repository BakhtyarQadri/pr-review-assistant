"""LangGraph state definitions for the PR review workflow."""

from __future__ import annotations

import operator
from typing import Annotated, TypedDict

from output.models import FileDiff, FileReview, Finding, PRReview


class PRReviewState(TypedDict):
    """Shared state passed between all nodes in the LangGraph workflow.

    LangGraph routes this dict through each node; nodes add/update fields.
    Annotated fields with operator.add are merged (not overwritten) when
    multiple parallel branches both write to the same field.
    """

    # ── Inputs (set by fetch_pr_node) ──────────────────────────────────────────
    pr_url: str
    pr_number: int
    repo_full_name: str
    pr_title: str
    pr_body: str
    files: list[FileDiff]

    # ── File filter results (set by validate_pr_node) ──────────────────────────
    reviewed_files: list[FileDiff]              # files that reached at least one agent
    skipped_files: list[str]                    # filenames skipped entirely (Tier 1)
    partial_files: list[str]                    # filenames with arch + security only (Tier 2)
    file_routing: dict[str, list[str]]          # file_path → node names; avoids re-computing in router

    # ── Timing ────────────────────────────────────────────────────────────────
    started_at: float                # time.time() captured in build_initial_state

    # ── Review findings (accumulated by parallel agent nodes) ──────────────────
    # operator.add on lists = concatenation — LangGraph merges findings across branches
    coding_findings: Annotated[list[Finding], operator.add]
    architecture_findings: Annotated[list[Finding], operator.add]
    security_findings: Annotated[list[Finding], operator.add]

    # ── Aggregated output (set by aggregate_node) ──────────────────────────────
    all_findings: list[Finding]
    file_reviews: list[FileReview]
    review: PRReview | None

    # ── Control ────────────────────────────────────────────────────────────────
    output_targets: list[str]   # e.g. ["console", "html", "github"]
    error: str | None
    # Injected per-invocation by LangGraph's Send() in workflow.py — not set in the base state.
    current_file: FileDiff | None
