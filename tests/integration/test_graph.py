"""Integration tests for the LangGraph workflow — mocks GitHub + Claude, no real API calls."""

from __future__ import annotations

import pytest

from graph.state import PRReviewState
from output.models import Category, FileDiff, Finding, Severity


# ── Fixtures ───────────────────────────────────────────────────────────────────

def _make_finding(severity: Severity, category: Category, file_path: str = "Foo.java") -> Finding:
    return Finding(
        file_path=file_path,
        severity=severity,
        category=category,
        rule_violated=f"{category.value} rule ({severity.value})",
        issue="Some issue",
        suggested_fix="Some fix",
    )


def _base_state() -> dict:
    """Minimal state dict for tests that bypass fetch_pr_node."""
    return {
        "pr_url": "https://github.com/test/repo/pull/1",
        "pr_number": 1,
        "repo_full_name": "test/repo",
        "pr_title": "Test PR",
        "pr_body": "",
        "files": [
            FileDiff(
                file_path="src/UserController.java",
                language="java",
                diff="+public void badMethod() { userRepository.findById(1); }",
            )
        ],
        "coding_findings": [],
        "architecture_findings": [],
        "security_findings": [],
        "all_findings": [],
        "file_reviews": [],
        "review": None,
        "output_targets": [],
        "error": None,
    }


# ── validate_pr_node ───────────────────────────────────────────────────────────

def test_validate_pr_node_passes_normal_pr():
    """validate_pr_node must not set error for a normal-sized PR."""
    from graph.nodes import validate_pr_node

    state = _base_state()
    result = validate_pr_node(state)
    assert result.get("error") is None


def test_validate_pr_node_errors_on_empty_files():
    """validate_pr_node must set error when there are no reviewable files."""
    from graph.nodes import validate_pr_node

    state = _base_state()
    state["files"] = []
    result = validate_pr_node(state)
    assert result["error"] is not None
    assert "no reviewable files" in result["error"].lower()



# ── aggregate_node ─────────────────────────────────────────────────────────────

def test_aggregate_node_merges_findings_from_all_agents(mocker):
    """aggregate_node must combine coding + architecture + security findings."""
    # Mock the summary generation so we don't hit the Claude API
    mocker.patch("graph.nodes.call_llm_for_summary", return_value="Test summary.")

    state = _base_state()
    state["coding_findings"] = [_make_finding(Severity.WARNING, Category.CODING_STANDARDS)]
    state["architecture_findings"] = [_make_finding(Severity.CRITICAL, Category.ARCHITECTURE)]
    state["security_findings"] = [_make_finding(Severity.CRITICAL, Category.SECURITY)]

    from graph.nodes import aggregate_node
    result = aggregate_node(state)

    assert result["review"] is not None
    assert result["review"].critical_count == 2
    assert result["review"].warning_count == 1
    assert result["review"].total_findings == 3


def test_aggregate_node_sorts_critical_first(mocker):
    """all_findings must be sorted CRITICAL → WARNING → SUGGESTION."""
    mocker.patch("graph.nodes.call_llm_for_summary", return_value="Summary.")

    state = _base_state()
    state["coding_findings"] = [
        _make_finding(Severity.SUGGESTION, Category.CODING_STANDARDS),
        _make_finding(Severity.CRITICAL, Category.CODING_STANDARDS),
        _make_finding(Severity.WARNING, Category.CODING_STANDARDS),
    ]

    from graph.nodes import aggregate_node
    result = aggregate_node(state)

    severities = [f.severity for f in result["all_findings"]]
    assert severities[0] == Severity.CRITICAL
    assert severities[-1] == Severity.SUGGESTION


def test_aggregate_node_clean_pr_has_zero_counts(mocker):
    """A PR with no findings must produce a PRReview with all counts at zero."""
    mocker.patch("graph.nodes.call_llm_for_summary", return_value="All clean.")

    state = _base_state()
    # All finding lists remain empty

    from graph.nodes import aggregate_node
    result = aggregate_node(state)

    review = result["review"]
    assert review.total_findings == 0
    assert review.passed is True


# ── format_output_node ─────────────────────────────────────────────────────────

def test_format_output_node_calls_console_formatter(mocker):
    """format_output_node must call print_review when 'console' is in output_targets."""
    # print_review is imported inside the function body, so patch it at its source module
    mock_print = mocker.patch("output.console_formatter.print_review")

    from output.models import PRReview
    state = _base_state()
    state["output_targets"] = ["console"]
    state["review"] = PRReview.from_file_reviews(
        pr_url="https://github.com/t/r/pull/1",
        pr_number=1,
        pr_title="Test",
        repo="t/r",
        file_reviews=[],
        summary="ok",
    )

    from graph.nodes import format_output_node
    format_output_node(state)
    mock_print.assert_called_once()


def test_format_output_node_does_nothing_without_review():
    """format_output_node must silently return if review is None (error path)."""
    state = _base_state()
    state["review"] = None
    state["output_targets"] = ["console", "html"]

    from graph.nodes import format_output_node
    result = format_output_node(state)  # must not raise
    assert result == {}


# ── build_graph ────────────────────────────────────────────────────────────────

def test_build_graph_compiles_without_error():
    """build_graph() must return a compiled graph without raising."""
    from graph.workflow import build_graph
    graph = build_graph()
    assert graph is not None
