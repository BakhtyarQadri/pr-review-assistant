"""Post review findings as inline and summary comments on a GitHub PR."""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

from github import GithubException
from github.PullRequest import PullRequest

from github_client.client import get_github_client
from output.models import Finding, PRReview, Severity

logger = logging.getLogger(__name__)

# Emoji badges used in GitHub comments to make severity visually obvious
_SEVERITY_BADGE = {
    Severity.CRITICAL: "🔴 **CRITICAL**",
    Severity.WARNING: "🟡 **WARNING**",
    Severity.SUGGESTION: "🔵 **SUGGESTION**",
}


@lru_cache(maxsize=1)
def _get_bot_login() -> str:
    """Return the authenticated user's login, cached for the process lifetime."""
    return get_github_client().get_user().login


def _delete_previous_bot_comments(pull: PullRequest) -> None:
    """Delete all inline review comments and summary comments previously posted by this bot.

    Two comment types to clean up:
    - Review comments: inline comments attached to specific diff lines.
    - Issue comments: the summary comment posted after every review.

    Pagination is sequential (GitHub returns pages one at a time), but each
    DELETE is an independent network call with no ordering requirement — so
    all deletes run in parallel via ThreadPoolExecutor.
    """
    bot_login = _get_bot_login()

    # Collect bot-owned comments first — pagination must stay sequential.
    to_delete = [
        c for c in pull.get_review_comments() if c.user.login == bot_login
    ] + [
        c for c in pull.get_issue_comments() if c.user.login == bot_login
    ]

    if not to_delete:
        return

    def _delete(comment) -> None:
        try:
            comment.delete()
        except GithubException:
            logger.warning("Could not delete comment %s — skipping.", comment.id)

    with ThreadPoolExecutor(max_workers=min(len(to_delete), 8)) as executor:
        for comment in to_delete:
            executor.submit(_delete, comment)


def get_pull_request(repo_full_name: str, pr_number: int) -> PullRequest:
    """Fetch the PullRequest object for posting comments."""
    client = get_github_client()
    repo = client.get_repo(repo_full_name)
    return repo.get_pull(pr_number)


def post_review(repo_full_name: str, pr_number: int, review: PRReview) -> None:
    """Delete previous bot comments then post the current review to GitHub.

    Cleanup runs first so re-reviews never stack comments on the PR.
    Inline comments are posted as a single batch review (1 API call).
    The summary is always posted as a separate issue comment so it can be
    deleted on the next re-review (PullRequestReview bodies have no DELETE endpoint).
    Falls back to individual comment calls if the batch is rejected by GitHub
    (e.g. a line number falls outside the current diff).

    Args:
        repo_full_name: e.g. 'owner/repo'
        pr_number: The PR number.
        review: The complete PRReview object containing all findings.
    """
    pull = get_pull_request(repo_full_name, pr_number)

    # Remove all comments from previous runs before posting the fresh review.
    _delete_previous_bot_comments(pull)

    # Group findings by (file_path, line_start) so multiple agents flagging the
    # same line produce one comment bubble instead of stacked separate ones.
    line_map: dict[tuple, list[Finding]] = {}
    for file_review in review.file_reviews:
        for finding in file_review.findings:
            if finding.line_start is not None:
                key = (finding.file_path, finding.line_start)
                line_map.setdefault(key, []).append(finding)

    inline_comments = [
        {
            "path": file_path,
            "line": line,
            "side": "RIGHT",
            "body": _build_grouped_inline_comment_body(findings),
        }
        for (file_path, line), findings in line_map.items()
    ]
    summary_body = _build_summary_body(review)

    # Post all inline comments in one batch API call.
    # Omitting commit lets GitHub default to the PR head — saves one GET /commits/{sha} call.
    # The commit object is only fetched in the fallback path where individual calls need it.
    if inline_comments:
        try:
            pull.create_review(body="", event="COMMENT", comments=inline_comments)
        except GithubException as exc:
            # Batch failed (likely a line number outside the diff) — fall back to
            # individual calls so partial inline coverage is preserved.
            logger.warning("Batch review creation failed (HTTP %s); falling back to individual comments.", exc.status)
            commit = pull.head.repo.get_commit(pull.head.sha)
            for (file_path, line), findings in line_map.items():
                try:
                    pull.create_review_comment(
                        body=_build_grouped_inline_comment_body(findings),
                        commit=commit,
                        path=file_path,
                        line=line,
                    )
                except GithubException:
                    pass  # line not in diff — finding still visible in summary comment

    # Summary is always an issue comment so it can be deleted on the next re-review.
    pull.create_issue_comment(summary_body)


def post_summary_comment(repo_full_name: str, pr_number: int, review: PRReview) -> None:
    """Post a standalone summary comment on the PR (used by external callers e.g. MCP)."""
    pull = get_pull_request(repo_full_name, pr_number)
    pull.create_issue_comment(_build_summary_body(review))


def _build_grouped_inline_comment_body(findings: list[Finding]) -> str:
    """Format multiple findings for the same line into one GitHub inline comment.

    Findings arrive already severity-sorted (CRITICAL → WARNING → SUGGESTION)
    from aggregate_node, so no re-sorting is needed here.
    """
    blocks = []
    for finding in findings:
        badge = _SEVERITY_BADGE[finding.severity]
        blocks.append(
            f"{badge}\n\n"
            f"**Rule violated:** {finding.rule_violated}\n\n"
            f"**Issue:** {finding.issue}\n\n"
            f"**Suggested fix:**\n{finding.suggested_fix}"
        )
    return "\n\n---\n\n".join(blocks)


def _build_summary_body(review: PRReview) -> str:
    """Format the complete PRReview as a Markdown summary comment."""
    status_icon = "✅ PR Reviewed — All Clear" if review.passed else "🔍 PR Reviewed — Violations Found"
    lines = [
        f"## {status_icon}",
        "",
        f"| 🔴 Critical | 🟡 Warnings | 🔵 Suggestions | Files reviewed |",
        f"|---|---|---|---|",
        f"| {review.critical_count} | {review.warning_count} | {review.suggestion_count} | {review.files_reviewed} |",
        "",
        f"### Summary",
        review.summary,
        "",
    ]

    # Skipped / partial file summary — mirrors the console filter output for consistency.
    if review.skipped_files or review.partial_files:
        lines.append("### File Coverage")
        if review.skipped_files:
            lines.append(f"- ⊘ **Skipped** (no review): `{'`, `'.join(review.skipped_files)}`")
        if review.partial_files:
            lines.append(f"- ↓ **Partial review** (arch + security only): `{'`, `'.join(review.partial_files)}`")
        lines.append("")

    if review.total_findings == 0:
        lines.append("No violations found. Looks good! 🎉")
    else:
        lines.append("### Findings by File")
        lines.append("")
        for file_review in review.file_reviews:
            if not file_review.findings:
                continue
            lines.append(f"#### `{file_review.file_path}`")
            lines.append("")
            for finding in file_review.findings:
                badge = _SEVERITY_BADGE[finding.severity]
                if finding.line_start:
                    line_ref = (
                        f" (line {finding.line_start}-{finding.line_end})"
                        if finding.line_end and finding.line_end != finding.line_start
                        else f" (line {finding.line_start})"
                    )
                else:
                    line_ref = ""
                lines.append(f"- {badge}{line_ref}: {finding.issue}")
            lines.append("")

    lines.append("---")
    local_dt = review.reviewed_at.astimezone()
    tz_offset = local_dt.strftime("%z")  # e.g. +0500
    tz_str = f"UTC{tz_offset[:3]}:{tz_offset[3:]}" if tz_offset else "UTC"
    elapsed_str = f" · Completed in {review.elapsed_seconds}s" if review.elapsed_seconds else ""
    lines.append(f"*Reviewed by PR Review Assistant at {local_dt.strftime('%Y-%m-%d %H:%M')} ({tz_str}){elapsed_str}*")
    return "\n".join(lines)
