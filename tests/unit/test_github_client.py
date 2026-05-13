"""Unit tests for github_client/ — mocks PyGitHub, no real network calls."""

from __future__ import annotations

import pytest

from github_client.pr_fetcher import _infer_language, _needs_full_file_context, _parse_pr_url


# ── _parse_pr_url ──────────────────────────────────────────────────────────────

def test_parse_pr_url_standard_format():
    """Standard https GitHub URL must parse correctly."""
    repo, number = _parse_pr_url("https://github.com/owner/repo/pull/42")
    assert repo == "owner/repo"
    assert number == 42


def test_parse_pr_url_without_https():
    """URL without https:// prefix must still parse."""
    repo, number = _parse_pr_url("github.com/my-org/my-repo/pull/100")
    assert repo == "my-org/my-repo"
    assert number == 100


def test_parse_pr_url_raises_on_invalid_format():
    """A non-PR URL must raise ValueError with a helpful message."""
    with pytest.raises(ValueError, match="Could not parse PR URL"):
        _parse_pr_url("https://github.com/owner/repo")


def test_parse_pr_url_raises_on_empty_string():
    """An empty string must raise ValueError."""
    with pytest.raises(ValueError):
        _parse_pr_url("")


# ── _infer_language ────────────────────────────────────────────────────────────

@pytest.mark.parametrize("filename,expected", [
    ("UserController.java", "java"),
    ("service.py", "python"),
    ("App.tsx", "typescript"),
    ("main.go", "go"),
    ("config.yml", "yaml"),
    ("schema.sql", "sql"),
    ("script.sh", "shell"),
    ("README.md", "markdown"),
    ("binary.exe", "unknown"),
    ("noextension", "unknown"),
])
def test_infer_language(filename: str, expected: str):
    """File extension must map to the correct language label."""
    assert _infer_language(filename) == expected


# ── _needs_full_file_context ──────────────────────────────────────────────────

def test_needs_full_context_false_when_hunk_starts_at_line_1():
    """A new file (hunk at +1) exposes the file beginning — no full fetch needed."""
    diff = "@@ -0,0 +1,20 @@\n+class Foo {\n+    void bar() {}\n+}\n"
    assert _needs_full_file_context(diff) is False


def test_needs_full_context_false_when_hunk_within_context_window():
    """A hunk starting at line 4 still shows from line 1 (3 context lines) — no fetch."""
    diff = "@@ -2,6 +4,7 @@\n context\n+new line\n context\n"
    assert _needs_full_file_context(diff) is False


def test_needs_full_context_true_when_hunk_starts_beyond_context_window():
    """A hunk starting at line 20 cannot show line 1 — full file is needed."""
    diff = "@@ -18,5 +20,6 @@\n context\n+new line\n context\n"
    assert _needs_full_file_context(diff) is True


def test_needs_full_context_true_when_no_hunk_headers():
    """When the diff has no @@ headers, conservatively return True."""
    assert _needs_full_file_context("+some added line\n") is True


def test_needs_full_context_uses_maximum_hunk_start():
    """When multiple hunks exist, the deepest one determines whether context is needed.

    A shallow hunk at line 1 does NOT mean class-level declarations above a deep
    hunk at line 20 are visible — the lines between hunks are never shown in the diff.
    """
    diff = (
        "@@ -18,3 +20,4 @@\n context\n+line A\n"  # deep hunk — class annotations above it are hidden
        "@@ -1,3 +1,4 @@\n context\n+line B\n"    # shallow hunk does not rescue the deep one
    )
    assert _needs_full_file_context(diff) is True


def test_needs_full_context_false_when_all_hunks_are_near_top():
    """When ALL hunks start within the context window, no file fetch is needed."""
    diff = (
        "@@ -1,3 +1,4 @@\n context\n+line A\n"
        "@@ -2,3 +3,4 @@\n context\n+line B\n"
    )
    assert _needs_full_file_context(diff) is False


def test_needs_full_context_true_for_multi_hunk_with_import_and_class_body():
    """Real-world scenario: import hunk at line 3 + method hunk at line 21.

    This is the exact diff shape from the test PR — the shallow import hunk
    previously caused file_content to be skipped, hiding class annotations
    (@RequiredArgsConstructor, @RequestMapping) that sit between the two hunks.
    """
    diff = (
        "@@ -3,6 +3,8 @@\n import A;\n+import B;\n import C;\n"   # import hunk at line 3
        "@@ -19,16 +21,19 @@\n public class UserController {\n"   # method hunk at line 21
    )
    assert _needs_full_file_context(diff) is True


# ── fetch_pr helpers ───────────────────────────────────────────────────────────

# Realistic deep diff: methods added at line 27 — class annotation is above the hunk.
# This is the EXACT diff shape that caused the false-positive 'unversioned endpoint' findings.
_DEEP_DIFF = "@@ -25,5 +27,8 @@\n context\n+    public ResponseEntity<User> createUser() {}\n"

# New-file diff: entire file is added starting at line 1 — class annotation IS in the diff.
_NEW_FILE_DIFF = "@@ -0,0 +1,10 @@\n+@RestController\n+@RequestMapping(\"/api/v1/users\")\n+public class UserController {}\n"


def _make_mock_pr_file(filename: str, patch: str | None, additions: int = 5, deletions: int = 2):
    """Create a mock PyGitHub File object."""
    return type("MockFile", (), {
        "filename": filename,
        "patch": patch,
        "additions": additions,
        "deletions": deletions,
    })()


def _make_mock_content(text: str = "class Foo {}"):
    """Create a mock PyGitHub ContentFile with decoded_content."""
    from unittest.mock import MagicMock
    mock = MagicMock()
    mock.decoded_content.decode.return_value = text
    return mock


def _make_mock_setup(mocker, pr_number: int, title: str, files: list):
    """Wire up mock GitHub client/repo/pull and patch _get_github_client."""
    from unittest.mock import MagicMock
    mock_pull = MagicMock()
    mock_pull.number = pr_number
    mock_pull.title = title
    mock_pull.body = ""
    mock_pull.state = "open"
    mock_pull.base.ref = "main"
    mock_pull.head.ref = "feature/branch"
    mock_pull.get_files.return_value = files

    mock_repo = MagicMock()
    mock_repo.get_pull.return_value = mock_pull

    mock_client = MagicMock()
    mock_client.get_repo.return_value = mock_repo

    # Patch the shared client factory at the usage point in pr_fetcher
    mocker.patch("github_client.pr_fetcher.get_github_client", return_value=mock_client)
    return mock_pull, mock_repo


# ── fetch_pr: the real-world failure scenarios ────────────────────────────────
# These tests replicate the exact cases that produced false positives in production.
# If these tests fail, the real tool will produce the same wrong output.

def test_fetch_pr_fetches_file_content_when_hunk_starts_deep(mocker):
    """Deep hunk (line 27): file_content must be fetched so agents see class-level annotations.

    This directly tests the false-positive root cause: methods added at lines 27/34/41
    were flagged as 'unversioned' because the class-level route prefix sat above the hunk
    and was invisible to the model — until file_content was introduced.
    """
    class_header = '@RestController\n@RequestMapping("/api/v1/users")\npublic class UserController {'
    mock_pull, mock_repo = _make_mock_setup(
        mocker, 42, "Add user endpoints",
        [_make_mock_pr_file("src/UserController.java", _DEEP_DIFF)],
    )
    mock_repo.get_contents.return_value = _make_mock_content(class_header)

    from github_client.pr_fetcher import fetch_pr
    metadata = fetch_pr("https://github.com/owner/repo/pull/42")

    # Agents must receive the class header so they can see the route prefix
    assert metadata.files[0].file_content != "", "file_content must not be empty for deep hunks"
    assert '@RequestMapping("/api/v1/users")' in metadata.files[0].file_content
    mock_repo.get_contents.assert_called_once()  # exactly one extra API call


def test_fetch_pr_does_not_fetch_file_content_when_hunk_near_top(mocker):
    """New-file diff (hunk at line 1): get_contents must NOT be called.

    When the diff already covers the file top, fetching it again wastes an API call
    and adds latency — especially harmful at scale with many files per PR.
    """
    mock_pull, mock_repo = _make_mock_setup(
        mocker, 5, "Add UserController",
        [_make_mock_pr_file("src/UserController.java", _NEW_FILE_DIFF)],
    )

    from github_client.pr_fetcher import fetch_pr
    metadata = fetch_pr("https://github.com/owner/repo/pull/5")

    assert metadata.files[0].file_content == "", "file_content must be empty when diff covers the top"
    mock_repo.get_contents.assert_not_called()  # no wasted API call


def test_fetch_pr_returns_pr_metadata_fields(mocker):
    """Basic PR metadata fields must be populated from the PyGitHub objects."""
    mock_pull, mock_repo = _make_mock_setup(
        mocker, 42, "Add user registration",
        [_make_mock_pr_file("src/UserController.java", _DEEP_DIFF)],
    )
    mock_pull.body = "Implements the registration feature"
    mock_pull.head.ref = "feature/registration"
    mock_repo.get_contents.return_value = _make_mock_content("public class UserController {}")

    from github_client.pr_fetcher import fetch_pr
    metadata = fetch_pr("https://github.com/owner/repo/pull/42")

    assert metadata.pr_number == 42
    assert metadata.pr_title == "Add user registration"
    assert metadata.repo_full_name == "owner/repo"
    assert len(metadata.files) == 1
    assert metadata.files[0].file_path == "src/UserController.java"
    assert metadata.files[0].language == "java"


def test_fetch_pr_skips_files_without_patch(mocker):
    """Files with no patch (renamed/binary) must be excluded from the result."""
    mock_pull, mock_repo = _make_mock_setup(
        mocker, 1, "Test",
        [
            _make_mock_pr_file("src/Foo.java", _DEEP_DIFF),   # has patch
            _make_mock_pr_file("src/Renamed.java", None),      # no patch — skip
            _make_mock_pr_file("image.png", None),             # no patch + skip ext
        ],
    )
    mock_repo.get_contents.return_value = _make_mock_content()

    from github_client.pr_fetcher import fetch_pr
    metadata = fetch_pr("https://github.com/owner/repo/pull/1")

    assert len(metadata.files) == 1
    assert metadata.files[0].file_path == "src/Foo.java"


def test_fetch_pr_includes_lock_files_with_patch(mocker):
    """Lock files that have a patch ARE included by pr_fetcher — policy-based skipping
    (Tier 1 / Tier 2) is handled downstream by file_filter.py so those files still appear
    in the File Coverage report. Only truly unfetchable files (no patch) are dropped here."""
    mock_pull, mock_repo = _make_mock_setup(
        mocker, 2, "Test",
        [
            _make_mock_pr_file("package-lock.json", "+{}"),    # has patch → included
            _make_mock_pr_file("yarn.lock", "+content"),       # has patch → included (filtered later)
            _make_mock_pr_file("src/App.java", _DEEP_DIFF),    # has patch → included
            _make_mock_pr_file("binary.png", None),            # no patch  → excluded
        ],
    )
    mock_repo.get_contents.return_value = _make_mock_content()

    from github_client.pr_fetcher import fetch_pr
    metadata = fetch_pr("https://github.com/owner/repo/pull/2")

    paths = [f.file_path for f in metadata.files]
    assert "package-lock.json" in paths
    assert "yarn.lock" in paths         # included — file_filter.py handles Tier 1 skipping
    assert "src/App.java" in paths
    assert "binary.png" not in paths    # excluded — no patch


def test_fetch_pr_file_content_truncated_to_header(mocker):
    """file_content must be capped at _MAX_FILE_HEADER_LINES with a truncation note.

    Uses a deep diff (_DEEP_DIFF) so the fetch is triggered — truncation only applies
    when file_content is actually fetched.
    """
    from github_client.pr_fetcher import _MAX_FILE_HEADER_LINES

    long_content = "\n".join(f"line {i}" for i in range(1, _MAX_FILE_HEADER_LINES + 10))
    mock_pull, mock_repo = _make_mock_setup(
        mocker, 4, "Test",
        [_make_mock_pr_file("src/Foo.java", _DEEP_DIFF)],
    )
    mock_repo.get_contents.return_value = _make_mock_content(long_content)

    from github_client.pr_fetcher import fetch_pr
    metadata = fetch_pr("https://github.com/owner/repo/pull/4")

    content = metadata.files[0].file_content
    assert content.count("\n") < _MAX_FILE_HEADER_LINES + 5  # truncated
    assert "more lines not shown" in content


def test_fetch_pr_file_content_empty_on_api_failure(mocker):
    """If get_contents raises for a deep-hunk file, file_content must be empty (graceful degradation).

    Uses a deep diff (_DEEP_DIFF) so the fetch attempt is triggered — the failure only
    matters when the code actually tries to call get_contents.
    """
    mock_pull, mock_repo = _make_mock_setup(
        mocker, 3, "Test",
        [_make_mock_pr_file("src/Foo.java", _DEEP_DIFF)],
    )
    mock_repo.get_contents.side_effect = Exception("API error")

    from github_client.pr_fetcher import fetch_pr
    metadata = fetch_pr("https://github.com/owner/repo/pull/3")

    assert metadata.files[0].file_content == ""


# ── comment_poster ─────────────────────────────────────────────────────────────

# ── _build_grouped_inline_comment_body ────────────────────────────────────────
# post_review batches findings per line into one comment — these tests verify
# the formatter for that grouped body.

def test_build_inline_comment_body_contains_severity_rule_and_fix():
    """Grouped inline comment body must include the severity badge, rule text, and suggested fix."""
    from output.models import Category, Finding, Severity
    from github_client.comment_poster import _build_grouped_inline_comment_body

    finding = Finding(
        file_path="Foo.java",
        line_start=10,
        severity=Severity.CRITICAL,
        category=Category.SECURITY,
        rule_violated="Never store passwords in plain text",
        issue="Password is hardcoded as a string literal.",
        suggested_fix="Use an environment variable instead.",
    )
    body = _build_grouped_inline_comment_body([finding])

    assert "CRITICAL" in body
    assert "Never store passwords in plain text" in body
    assert "Password is hardcoded" in body
    assert "environment variable" in body


def test_build_inline_comment_body_uses_correct_badge_for_each_severity():
    """Each severity level must produce a distinct visual badge in the comment."""
    from output.models import Category, Finding, Severity
    from github_client.comment_poster import _build_grouped_inline_comment_body

    for severity, expected_text in [
        (Severity.CRITICAL, "CRITICAL"),
        (Severity.WARNING, "WARNING"),
        (Severity.SUGGESTION, "SUGGESTION"),
    ]:
        finding = Finding(
            file_path="Foo.java",
            severity=severity,
            category=Category.CODING_STANDARDS,
            rule_violated="Some rule",
            issue="Some issue.",
            suggested_fix="Some fix.",
        )
        assert expected_text in _build_grouped_inline_comment_body([finding])


# ── _build_summary_body ────────────────────────────────────────────────────────

def test_build_summary_body_clean_pr_shows_no_violations_message():
    """A PR with zero findings must include the 'No violations found' message."""
    from output.models import PRReview
    from github_client.comment_poster import _build_summary_body

    review = PRReview.from_file_reviews(
        pr_url="https://github.com/o/r/pull/1",
        pr_number=1,
        pr_title="Clean PR",
        repo="o/r",
        file_reviews=[],
        summary="All good.",
    )
    body = _build_summary_body(review)

    assert "All Clear" in body
    assert "No violations found" in body
    assert "Reviewed by PR Review Assistant" in body


def test_build_summary_body_lists_findings_grouped_by_file():
    """A PR with findings must list each file and its finding severity in the body."""
    from output.models import Category, FileReview, Finding, PRReview, Severity
    from github_client.comment_poster import _build_summary_body

    finding = Finding(
        file_path="src/UserController.java",
        severity=Severity.CRITICAL,
        category=Category.SECURITY,
        rule_violated="No hardcoded secrets",
        issue="API key hardcoded.",
        suggested_fix="Use env var.",
    )
    review = PRReview.from_file_reviews(
        pr_url="https://github.com/o/r/pull/5",
        pr_number=5,
        pr_title="Feature PR",
        repo="o/r",
        file_reviews=[FileReview(file_path="src/UserController.java", language="java", findings=[finding])],
        summary="Has issues.",
    )
    body = _build_summary_body(review)

    assert "src/UserController.java" in body
    assert "CRITICAL" in body
    assert "API key hardcoded" in body


def test_post_summary_comment_calls_create_issue_comment(mocker):
    """post_summary_comment must call pull.create_issue_comment once."""
    from unittest.mock import MagicMock
    from output.models import PRReview

    mock_pull = MagicMock()
    mock_repo = MagicMock()
    mock_repo.get_pull.return_value = mock_pull
    mock_client = MagicMock()
    mock_client.get_repo.return_value = mock_repo
    # Patch the shared client factory at the usage point in comment_poster
    mocker.patch("github_client.comment_poster.get_github_client", return_value=mock_client)

    review = PRReview.from_file_reviews(
        pr_url="https://github.com/o/r/pull/1",
        pr_number=1,
        pr_title="Test PR",
        repo="o/r",
        file_reviews=[],
        summary="No issues.",
    )

    from github_client.comment_poster import post_summary_comment
    post_summary_comment("o/r", 1, review)

    mock_pull.create_issue_comment.assert_called_once()
    body = mock_pull.create_issue_comment.call_args[0][0]
    assert "Reviewed by PR Review Assistant" in body
