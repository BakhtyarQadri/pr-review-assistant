"""LangGraph node functions — each node receives PRReviewState and returns a partial update."""

from __future__ import annotations

import logging
import time
from typing import Any

from agents.base_agent import call_llm_for_summary
from github_client.pr_fetcher import fetch_pr
from graph.file_filter import get_relevant_nodes
from graph.state import PRReviewState
from output.models import FileDiff, FileReview, Finding, PRReview, Severity

logger = logging.getLogger(__name__)


# ── fetch_pr_node ──────────────────────────────────────────────────────────────

def fetch_pr_node(state: PRReviewState) -> dict[str, Any]:
    """Fetch PR metadata and file diffs from GitHub.

    Takes pr_url from state, calls the GitHub API, and populates all PR fields.
    """
    try:
        metadata = fetch_pr(state["pr_url"])
    except Exception as e:
        return {"error": f"Failed to fetch PR: {e}"}

    return {
        "pr_number": metadata.pr_number,
        "pr_title": metadata.pr_title,
        "pr_body": metadata.pr_body,
        "repo_full_name": metadata.repo_full_name,
        "files": metadata.files,
        "error": None,
    }


# ── validate_pr_node ───────────────────────────────────────────────────────────

def validate_pr_node(state: PRReviewState) -> dict[str, Any]:
    """Guard node: classify files by tier and block empty PRs.

    Returns an error string in state if validation fails; the workflow checks
    this field before proceeding.
    """
    if state.get("error"):
        return {}  # Already errored in fetch — pass through

    files = state.get("files", [])

    if not files:
        return {"error": "This PR has no reviewable files (all files were skipped or had no diff)."}

    # Classify files by tier FIRST so limits apply only to files agents will actually work on.
    # file_routing stores which nodes each file goes to — avoids recomputing in the router.
    skipped_files: list[str] = []
    partial_files: list[str] = []
    reviewed_files: list[FileDiff] = []
    file_routing: dict[str, list[str]] = {}

    for f in files:
        agent_nodes = get_relevant_nodes(f.file_path)
        filename = f.file_path.replace("\\", "/").split("/")[-1]
        if not agent_nodes:
            skipped_files.append(filename)
        elif len(agent_nodes) < 3:
            partial_files.append(filename)
            reviewed_files.append(f)
            file_routing[f.file_path] = agent_nodes
        else:
            reviewed_files.append(f)
            file_routing[f.file_path] = agent_nodes

    if not reviewed_files:
        return {"error": "All files in this PR were skipped by the file filter (docs, binaries, or lock files only)."}

    return {
        "skipped_files": skipped_files,
        "partial_files": partial_files,
        "reviewed_files": reviewed_files,
        "file_routing": file_routing,
        "files": [],  # clear raw list — reviewed_files is now the source of truth
    }


# ── per-file agent nodes ────────────────────────────────────────────────────────
# These are called in parallel via LangGraph's Send() API — one invocation per file.

def coding_standards_node(state: PRReviewState) -> dict[str, Any]:
    """Review a single file for coding standards violations.

    State['files'] contains all files; each Send() call passes a full copy of
    state — nodes pick the file they need via a 'current_file' key injected by Send().
    """
    file: FileDiff = state["current_file"]  # injected by Send() in workflow.py
    from agents.code_agent import review_coding_standards
    findings = review_coding_standards(file.file_path, file.diff, file.file_content)
    return {"coding_findings": findings}


def architecture_node(state: PRReviewState) -> dict[str, Any]:
    """Review a single file for architectural violations."""
    file: FileDiff = state["current_file"]
    from agents.architecture_agent import review_architecture
    findings = review_architecture(file.file_path, file.diff, file.file_content)
    return {"architecture_findings": findings}


def security_node(state: PRReviewState) -> dict[str, Any]:
    """Review a single file for security vulnerabilities."""
    file: FileDiff = state["current_file"]
    from agents.security_agent import review_security
    findings = review_security(file.file_path, file.diff, file.file_content)
    return {"security_findings": findings}


# ── aggregate_node ─────────────────────────────────────────────────────────────

def aggregate_node(state: PRReviewState) -> dict[str, Any]:
    """Merge all findings from the three parallel agent branches into file-level reviews.

    Groups findings by file, sorts them CRITICAL → WARNING → SUGGESTION within
    each file, and produces the final PRReview object.
    """
    all_findings: list[Finding] = (
        state.get("coding_findings", [])
        + state.get("architecture_findings", [])
        + state.get("security_findings", [])
    )

    # Sort by severity (CRITICAL first) so the most important issues appear first
    severity_order = {Severity.CRITICAL: 0, Severity.WARNING: 1, Severity.SUGGESTION: 2}
    all_findings.sort(key=lambda f: severity_order[f.severity])

    # Deduplicate: same file + same line + same rule = redundant finding.
    # Different agents can independently flag the same line citing the same rule;
    # showing it twice erodes trust in the report.
    seen_keys: set[tuple] = set()
    deduped: list[Finding] = []
    for f in all_findings:
        key = (f.file_path, f.line_start, f.rule_violated.lower().strip())
        if key not in seen_keys:
            seen_keys.add(key)
            deduped.append(f)
    all_findings = deduped

    # Group findings by file path
    file_map: dict[str, list[Finding]] = {}
    for finding in all_findings:
        file_map.setdefault(finding.file_path, []).append(finding)

    # Build FileReview objects from files that actually reached an agent.
    # reviewed_files is set by validate_pr_node and excludes Tier-1 skipped files.
    files = state.get("reviewed_files", [])
    file_reviews: list[FileReview] = []
    scanned_paths: set[str] = set()
    for f in files:
        scanned_paths.add(f.file_path)
        file_reviews.append(
            FileReview(
                file_path=f.file_path,
                language=f.language,
                findings=file_map.get(f.file_path, []),
            )
        )

    # Include any findings whose file_path wasn't in the scanned list
    # (guards against path mismatches between agent output and original diff list)
    for fp, fp_findings in file_map.items():
        if fp not in scanned_paths:
            file_reviews.append(FileReview(file_path=fp, language="unknown", findings=fp_findings))

    elapsed_seconds = time.time() - state.get("started_at", time.time())

    # Summary generation is best-effort: a network or quota failure here must NOT
    # discard the findings that the three agents already computed successfully.
    try:
        summary = call_llm_for_summary(
            pr_title=state["pr_title"],
            all_findings=all_findings,
            files_reviewed=len(files),
        )
    except Exception as exc:
        logger.warning("Summary generation failed, using deterministic fallback: %s", exc)
        critical = sum(1 for f in all_findings if f.severity == Severity.CRITICAL)
        warnings = sum(1 for f in all_findings if f.severity == Severity.WARNING)
        suggestions = sum(1 for f in all_findings if f.severity == Severity.SUGGESTION)
        summary = (
            f"Review of '{state['pr_title']}' found {critical} critical issue(s), "
            f"{warnings} warning(s), and {suggestions} suggestion(s) "
            f"across {len(files)} file(s)."
        )

    review = PRReview.from_file_reviews(
        pr_url=state["pr_url"],
        pr_number=state["pr_number"],
        pr_title=state["pr_title"],
        repo=state["repo_full_name"],
        file_reviews=file_reviews,
        summary=summary,
        skipped_files=state.get("skipped_files", []),
        partial_files=state.get("partial_files", []),
        elapsed_seconds=round(elapsed_seconds, 1),
    )

    return {
        "all_findings": all_findings,
        "file_reviews": file_reviews,
        "review": review,
    }


# ── format_output_node ─────────────────────────────────────────────────────────

def format_output_node(state: PRReviewState) -> dict[str, Any]:
    """Dispatch the completed review to the requested output targets.

    Each output target is wrapped independently: a failure in one (e.g. disk full
    for HTML, or a GitHub rate-limit for the comment) does not abort the others
    or discard the review result.

    output_targets controls which outputs are produced:
    - "console" → Rich formatted terminal output
    - "html"    → HTML report file saved to disk
    - "github"  → Inline + summary comments posted to the GitHub PR
    """
    review = state.get("review")
    if not review:
        return {}

    targets = state.get("output_targets", ["console"])

    if "console" in targets:
        try:
            from output.console_formatter import print_review
            print_review(review)
        except Exception as exc:
            logger.warning("Console output failed: %s", exc)

    if "html" in targets:
        try:
            from output.html_formatter import save_html_report
            save_html_report(review)
        except Exception as exc:
            logger.warning("HTML report failed: %s", exc)

    if "github" in targets:
        try:
            from github_client.comment_poster import post_review
            post_review(state["repo_full_name"], state["pr_number"], review)
        except Exception as exc:
            logger.warning("GitHub comment posting failed: %s", exc)

    return {}
