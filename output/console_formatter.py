"""Rich-formatted terminal output for PR review results."""

from __future__ import annotations

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich import box
from rich.text import Text

from output.models import Category, PRReview, Severity

console = Console()

# Hex codes match HTML report exactly so CLI and HTML show identical colours.
_SEVERITY_STYLE = {
    Severity.CRITICAL: "bold #f85149",
    Severity.WARNING: "bold #f9c74f",
    Severity.SUGGESTION: "bold #388bfd",
}

_CATEGORY_LABEL = {
    Category.CODING_STANDARDS: "Code Style",
    Category.ARCHITECTURE:     "Architecture",
    Category.SECURITY:         "Security",
}


def print_review(review: PRReview) -> None:
    """Print the full PR review to the terminal using Rich formatting.

    Args:
        review: The completed PRReview object to display.
    """
    _print_header(review)

    if review.total_findings == 0:
        console.print("\n[bold green]PASSED[/bold green] — No violations found. This PR looks clean.\n")
        return

    for file_review in review.file_reviews:
        if not file_review.findings:
            continue
        _print_file_section(file_review.file_path, file_review.language, file_review.findings)

    _print_summary(review)


def _print_header(review: PRReview) -> None:
    """Print the PR title and top-level counts."""
    if review.passed:
        status = "[bold green]PASSED[/bold green]"
    else:
        status = "[bold red]VIOLATIONS FOUND[/bold red]"

    title = Text.from_markup(f"{status}  PR #{review.pr_number}: {review.pr_title}")

    console.print()
    console.print(Panel(title, subtitle=review.pr_url, box=box.ROUNDED))

    # Summary counts table
    counts = Table(show_header=True, box=box.SIMPLE, padding=(0, 2))
    counts.add_column("[bold #f85149]Criticals[/bold #f85149]", justify="center")
    counts.add_column("[bold #f9c74f]Warnings[/bold #f9c74f]", justify="center")
    counts.add_column("[bold #388bfd]Suggestions[/bold #388bfd]", justify="center")
    counts.add_column("Files reviewed", justify="center")
    counts.add_row(
        str(review.critical_count),
        str(review.warning_count),
        str(review.suggestion_count),
        str(review.files_reviewed),
    )
    console.print(counts)


def _print_file_section(file_path: str, language: str, findings: list) -> None:
    """Print all findings for a single file."""
    table = Table(
        title=f"[bold cyan]{file_path}[/bold cyan] [dim]({language})[/dim]",
        show_header=True,
        box=box.ROUNDED,
        show_lines=True,
        expand=True,
    )
    table.add_column("Severity", style="bold", width=12)
    table.add_column("Category", width=14)
    table.add_column("Line", width=6)
    table.add_column("Rule violated", style="dim", width=35)
    table.add_column("Issue", ratio=2)
    table.add_column("Suggested fix", ratio=3)

    for finding in findings:
        style = _SEVERITY_STYLE[finding.severity]
        if finding.line_start:
            line_str = f"{finding.line_start}-{finding.line_end}" if finding.line_end and finding.line_end != finding.line_start else str(finding.line_start)
        else:
            line_str = "-"

        table.add_row(
            Text.from_markup(f"[{style}]{finding.severity.value}[/{style}]"),
            _CATEGORY_LABEL.get(finding.category, finding.category.value),
            line_str,
            finding.rule_violated,
            finding.issue,
            finding.suggested_fix,
        )

    console.print(table)
    console.print()


def _print_summary(review: PRReview) -> None:
    """Print the overall summary paragraph."""
    console.print(Panel(
        review.summary,
        title="[bold]Overall Summary[/bold]",
        box=box.ROUNDED,
        padding=(1, 2),
    ))
    console.print()
