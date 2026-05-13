"""Custom MCP server exposing PR review tools for use directly in Claude Code.

Named 'pr_mcp' (not 'mcp') to avoid conflicting with the official 'mcp' Python
library that fastmcp depends on internally.
"""

from __future__ import annotations

import os

from dotenv import load_dotenv
from fastmcp import FastMCP

load_dotenv()

mcp = FastMCP(
    name="pr-review-assistant",
    instructions=(
        "Tools for reviewing GitHub pull requests against coding standards, "
        "architectural guidelines, and security best practices. "
        "Use review_pr to run a full automated review. "
        "Use get_relevant_standards to look up specific rules."
    ),
)


@mcp.tool()
def review_pr(
    pr_url: str,
    output_targets: list[str] | None = None,
) -> dict:
    """Run a full AI-powered review of a GitHub PR.

    Fetches the PR from GitHub, runs coding standards, architecture, and security
    checks on each file using RAG + Claude agents, and returns the complete review.

    Args:
        pr_url: Full GitHub PR URL, e.g. https://github.com/owner/repo/pull/42
        output_targets: Where to send the output. Options: 'console', 'html', 'github'.
                        Defaults to ['console'] so results appear in the Claude Code session.

    Returns:
        A dict representation of the PRReview — includes findings grouped by file,
        severity counts, and an overall summary.
    """
    if output_targets is None:
        output_targets = ["console"]

    from rag.store import ensure_index_is_fresh
    ensure_index_is_fresh()

    from graph.workflow import build_initial_state, get_graph

    initial_state = build_initial_state(pr_url, output_targets)
    graph = get_graph()
    final_state = graph.invoke(initial_state)

    if final_state.get("error"):
        return {"error": final_state["error"]}

    review = final_state.get("review")
    if not review:
        return {"error": "Review completed but produced no output"}

    return review.model_dump(mode="json")


@mcp.tool()
def get_relevant_standards(
    code_snippet: str,
    category: str,
    top_k: int = 3,
) -> list[dict]:
    """Look up the most relevant standards rules for a given code snippet.

    Useful when you want to understand which rules apply to a piece of code
    before deciding whether it's a violation.

    Args:
        code_snippet: A code snippet or description of what you're checking.
        category: Which standards to search. One of: 'coding_standards', 'architecture', 'security'.
        top_k: Number of matching rules to return (default 3).

    Returns:
        List of matching rule dicts with 'text', 'section', and 'score' fields.
    """
    from rag.retriever import retrieve

    rules = retrieve(code_snippet, category, top_k=top_k)
    return [
        {"text": r.text, "section": r.section, "score": round(r.score, 4)}
        for r in rules
    ]


@mcp.tool()
def post_pr_comment(
    repo_full_name: str,
    pr_number: int,
    comment_body: str,
) -> dict:
    """Post a comment on a GitHub PR.

    Args:
        repo_full_name: Repository in 'owner/repo' format.
        pr_number: The PR number.
        comment_body: Markdown-formatted comment text to post.

    Returns:
        A dict with 'success': True or 'error': '<message>'.
    """
    try:
        from github_client.comment_poster import get_pull_request
        pull = get_pull_request(repo_full_name, pr_number)
        pull.create_issue_comment(comment_body)
        return {"success": True, "pr": f"{repo_full_name}#{pr_number}"}
    except Exception as e:
        return {"error": str(e)}


if __name__ == "__main__":
    mcp.run()
