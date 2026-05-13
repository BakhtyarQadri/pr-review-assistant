"""Fetch pull request metadata and per-file diffs from GitHub using PyGitHub."""

from __future__ import annotations

import logging
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field

from github import GithubException
from github.PullRequest import PullRequest

from github_client.client import get_github_client
from output.models import FileDiff

logger = logging.getLogger(__name__)


@dataclass
class PRMetadata:
    """Top-level metadata about a pull request."""

    pr_url: str
    pr_number: int
    pr_title: str
    pr_body: str
    repo_full_name: str   # "owner/repo"
    base_branch: str
    head_branch: str
    files: list[FileDiff] = field(default_factory=list)


# Maps common file extensions to a language label used in prompts and reports
_EXTENSION_TO_LANGUAGE: dict[str, str] = {
    ".java": "java",
    ".kt": "kotlin",
    ".scala": "scala",
    ".py": "python",
    ".ts": "typescript",
    ".tsx": "typescript",
    ".js": "javascript",
    ".jsx": "javascript",
    ".go": "go",
    ".rs": "rust",
    ".cs": "csharp",
    ".cpp": "cpp",
    ".c": "c",
    ".rb": "ruby",
    ".php": "php",
    ".yaml": "yaml",
    ".yml": "yaml",
    ".json": "json",
    ".xml": "xml",
    ".sql": "sql",
    ".sh": "shell",
    ".md": "markdown",
}


# GitHub provides this many context lines on each side of a hunk by default.
_GITHUB_DIFF_CONTEXT_LINES = 3

# Maximum lines of a file's header section kept for model context.
# Class/module declarations, annotations, and field definitions are virtually
# always within the first 60 lines of a well-structured file. Capping here
# keeps token cost predictable as files grow larger.
_MAX_FILE_HEADER_LINES = 60


def _needs_full_file_context(diff: str) -> bool:
    """Return True when any hunk in the diff starts beyond the context window.

    GitHub shows _GITHUB_DIFF_CONTEXT_LINES (3) unchanged lines before each hunk.
    A hunk starting at new-file line N exposes content from max(1, N - 3).

    We use the MAXIMUM hunk start, not the minimum: a shallow hunk (e.g. import
    additions at line 3) does NOT guarantee that class-level declarations above a
    deeper hunk (e.g. method changes at line 21) are visible in the diff context.
    In a multi-hunk diff, the lines between hunks are never shown — so annotations
    that sit between the last shallow hunk and the first deep hunk are invisible.
    """
    hunk_starts: list[int] = []
    for line in diff.splitlines():
        if line.startswith("@@"):
            m = re.match(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,\d+)? @@", line)
            if m:
                hunk_starts.append(int(m.group(1)))

    # No @@ headers → diff format is unexpected; fetch conservatively.
    if not hunk_starts:
        return True

    # Fetch when the deepest hunk could have class/module declarations above its
    # context window that are not covered by any shallower hunk.
    return max(hunk_starts) > _GITHUB_DIFF_CONTEXT_LINES + 1


def _infer_language(filename: str) -> str:
    """Guess the programming language from the file extension."""
    ext = "." + filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    return _EXTENSION_TO_LANGUAGE.get(ext, "unknown")


def _parse_pr_url(pr_url: str) -> tuple[str, int]:
    """Extract repo full name and PR number from a GitHub PR URL.

    Args:
        pr_url: e.g. 'https://github.com/owner/repo/pull/42'

    Returns:
        Tuple of (repo_full_name, pr_number), e.g. ('owner/repo', 42)

    Raises:
        ValueError: If the URL format is not recognised.
    """
    # Match both https://github.com/owner/repo/pull/42 and github.com/owner/repo/pull/42
    match = re.search(r"github\.com/([^/]+/[^/]+)/pull/(\d+)", pr_url)
    if not match:
        raise ValueError(
            f"Could not parse PR URL: '{pr_url}'\n"
            f"Expected format: https://github.com/owner/repo/pull/42"
        )
    return match.group(1), int(match.group(2))


def fetch_pr(pr_url: str) -> PRMetadata:
    """Fetch a GitHub PR and return its metadata and all reviewable file diffs.

    Skips binary files, lockfiles, and files with no diff (e.g. renamed-only).

    Args:
        pr_url: Full GitHub PR URL, e.g. 'https://github.com/owner/repo/pull/42'.

    Returns:
        PRMetadata containing PR info and a FileDiff for each reviewable file.

    Raises:
        ValueError: If the URL is malformed.
        GithubException: If the token lacks permissions or the PR doesn't exist.
    """
    client = get_github_client()
    repo_full_name, pr_number = _parse_pr_url(pr_url)

    try:
        repo = client.get_repo(repo_full_name)
        pull: PullRequest = repo.get_pull(pr_number)
    except GithubException as e:
        raise GithubException(
            e.status,
            f"Failed to fetch PR #{pr_number} from {repo_full_name}.\n"
            f"Check your GITHUB_TOKEN has 'repo' scope and the PR exists.\n"
            f"GitHub said: {e.data}",
        )

    if pull.state != "open":
        state_label = "merged" if pull.merged else "closed"
        raise ValueError(
            f"PR #{pr_number} is {state_label} and cannot be reviewed. "
            f"Only open pull requests are supported."
        )

    # Phase 1: Collect all patchable files (paginated iterator must stay sequential).
    # Policy-based skipping (docs, lock files, config) is handled downstream by
    # file_filter.py so those files appear in the "File Coverage" report section.
    # Only truly unfetchable files (binary/renamed with no patch) are dropped here.
    raw_files = [f for f in pull.get_files() if f.patch]

    # Phase 2: Identify which files need the full header fetched from the GitHub
    # contents API (deep hunks that miss class/module declarations at the top).
    need_content = [f for f in raw_files if _needs_full_file_context(f.patch)]

    # Phase 3: Fetch file content in parallel — each call is an independent network
    # round-trip, so parallelism cuts wall-clock fetch time proportionally.
    content_map: dict[str, str] = {}
    if need_content:
        def _fetch(pr_file) -> tuple[str, str]:
            try:
                content_file = repo.get_contents(pr_file.filename, ref=pull.head.sha)
                raw = content_file.decoded_content.decode("utf-8", errors="replace")
                lines = raw.splitlines()
                text = "\n".join(lines[:_MAX_FILE_HEADER_LINES])
                if len(lines) > _MAX_FILE_HEADER_LINES:
                    text += f"\n... [{len(lines) - _MAX_FILE_HEADER_LINES} more lines not shown]"
                return pr_file.filename, text
            except Exception:
                return pr_file.filename, ""  # graceful degradation — agents use diff-only context

        with ThreadPoolExecutor(max_workers=min(len(need_content), 8)) as executor:
            futures = {executor.submit(_fetch, f): f.filename for f in need_content}
            for future in as_completed(futures):
                filename, content = future.result()
                content_map[filename] = content

    # Phase 4: Build FileDiff objects from the collected data.
    files: list[FileDiff] = [
        FileDiff(
            file_path=f.filename,
            language=_infer_language(f.filename),
            diff=f.patch,
            additions=f.additions,
            deletions=f.deletions,
            file_content=content_map.get(f.filename, ""),
        )
        for f in raw_files
    ]

    return PRMetadata(
        pr_url=pr_url,
        pr_number=pull.number,
        pr_title=pull.title,
        pr_body=pull.body or "",
        repo_full_name=repo_full_name,
        base_branch=pull.base.ref,
        head_branch=pull.head.ref,
        files=files,
    )
