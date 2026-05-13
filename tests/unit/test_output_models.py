"""Unit tests for output/models.py — pure Pydantic validation, no I/O."""

from __future__ import annotations

import pytest

from output.models import Category, FileReview, Finding, PRReview, Severity


# ── Finding ────────────────────────────────────────────────────────────────────

def test_finding_valid_construction():
    """A fully specified Finding must construct without errors."""
    f = Finding(
        file_path="src/UserController.java",
        line_start=10,
        line_end=15,
        severity=Severity.CRITICAL,
        category=Category.ARCHITECTURE,
        rule_violated="Controllers must NEVER call Repository layer directly",
        issue="UserController calls UserRepository.findById() directly, bypassing the service layer.",
        suggested_fix="Inject UserService instead and call userService.findById(id).",
    )
    assert f.severity == Severity.CRITICAL
    assert f.line_start == 10


def test_finding_without_line_numbers():
    """line_start and line_end are optional — both None must be valid."""
    f = Finding(
        file_path="src/Foo.java",
        severity=Severity.SUGGESTION,
        category=Category.CODING_STANDARDS,
        rule_violated="No abbreviations in variable names",
        issue="Variable 'usr' is abbreviated.",
        suggested_fix="Rename to 'user'.",
    )
    assert f.line_start is None
    assert f.line_end is None


def test_finding_rejects_line_end_before_line_start():
    """line_end < line_start must raise a ValidationError."""
    with pytest.raises(Exception, match="line_end"):
        Finding(
            file_path="src/Foo.java",
            line_start=20,
            line_end=5,   # before line_start — invalid
            severity=Severity.WARNING,
            category=Category.SECURITY,
            rule_violated="some rule",
            issue="issue",
            suggested_fix="fix",
        )


def test_finding_same_line_start_and_end_is_valid():
    """line_start == line_end (single line finding) must be accepted."""
    f = Finding(
        file_path="Foo.java",
        line_start=7,
        line_end=7,
        severity=Severity.WARNING,
        category=Category.CODING_STANDARDS,
        rule_violated="rule",
        issue="issue",
        suggested_fix="fix",
    )
    assert f.line_start == f.line_end == 7


def test_finding_severity_enum_values():
    """Severity enum must have exactly the three required levels."""
    values = {s.value for s in Severity}
    assert values == {"CRITICAL", "WARNING", "SUGGESTION"}


def test_finding_category_enum_values():
    """Category enum must have exactly the three required categories."""
    values = {c.value for c in Category}
    assert values == {"coding_standards", "architecture", "security"}


# ── FileReview ─────────────────────────────────────────────────────────────────

def _make_finding(severity: Severity) -> Finding:
    return Finding(
        file_path="Foo.java",
        severity=severity,
        category=Category.CODING_STANDARDS,
        rule_violated="rule",
        issue="issue",
        suggested_fix="fix",
    )


def test_file_review_counts_by_severity():
    """critical_count, warning_count, suggestion_count must reflect findings list."""
    fr = FileReview(
        file_path="src/Foo.java",
        language="java",
        findings=[
            _make_finding(Severity.CRITICAL),
            _make_finding(Severity.CRITICAL),
            _make_finding(Severity.WARNING),
            _make_finding(Severity.SUGGESTION),
        ],
    )
    assert fr.critical_count == 2
    assert fr.warning_count == 1
    assert fr.suggestion_count == 1


def test_file_review_empty_findings():
    """A FileReview with no findings must have all counts at zero."""
    fr = FileReview(file_path="Clean.java", language="java")
    assert fr.critical_count == 0
    assert fr.warning_count == 0
    assert fr.suggestion_count == 0


# ── PRReview ───────────────────────────────────────────────────────────────────

def _make_file_review(criticals: int, warnings: int, suggestions: int) -> FileReview:
    findings = (
        [_make_finding(Severity.CRITICAL)] * criticals
        + [_make_finding(Severity.WARNING)] * warnings
        + [_make_finding(Severity.SUGGESTION)] * suggestions
    )
    return FileReview(file_path="File.java", language="java", findings=findings)


def test_pr_review_from_file_reviews_aggregates_counts():
    """from_file_reviews must sum counts correctly across all files."""
    review = PRReview.from_file_reviews(
        pr_url="https://github.com/o/r/pull/1",
        pr_number=1,
        pr_title="My PR",
        repo="o/r",
        file_reviews=[
            _make_file_review(1, 2, 0),
            _make_file_review(0, 1, 3),
        ],
        summary="Overall looks okay.",
    )
    assert review.critical_count == 1
    assert review.warning_count == 3
    assert review.suggestion_count == 3
    assert review.total_findings == 7
    assert review.files_reviewed == 2


def test_pr_review_passed_is_false_when_critical_findings_exist():
    """passed must be False when any CRITICAL finding exists."""
    review = PRReview.from_file_reviews(
        pr_url="https://github.com/o/r/pull/2",
        pr_number=2,
        pr_title="Bad PR",
        repo="o/r",
        file_reviews=[_make_file_review(1, 0, 0)],
        summary="Has critical issues.",
    )
    assert review.passed is False


def test_pr_review_passed_is_true_with_no_criticals():
    """passed must be True when there are only warnings/suggestions."""
    review = PRReview.from_file_reviews(
        pr_url="https://github.com/o/r/pull/3",
        pr_number=3,
        pr_title="Clean PR",
        repo="o/r",
        file_reviews=[_make_file_review(0, 1, 2)],
        summary="Minor issues only.",
    )
    assert review.passed is True


def test_pr_review_serialises_to_dict():
    """model_dump() must return a plain dict (needed for JSON responses)."""
    review = PRReview.from_file_reviews(
        pr_url="https://github.com/o/r/pull/4",
        pr_number=4,
        pr_title="Test",
        repo="o/r",
        file_reviews=[],
        summary="Empty PR.",
    )
    d = review.model_dump()
    assert isinstance(d, dict)
    assert d["pr_number"] == 4
