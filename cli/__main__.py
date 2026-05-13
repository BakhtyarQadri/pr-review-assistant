"""CLI entry point — run with: python -m cli review --pr-url <url>"""

from __future__ import annotations

import logging
import sys
import warnings
from typing import Annotated

import typer
from dotenv import load_dotenv
from rich.console import Console

# Force UTF-8 on Windows so Rich tables and special characters render without crashes.
# cp1252 (Windows default) can't encode Rich's internal ellipsis and box characters.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

# Load .env before any other imports that might need environment variables
load_dotenv()

# Show standards index status messages (INFO) without enabling noisy third-party loggers.
logging.basicConfig(level=logging.WARNING, format="  %(message)s")
logging.getLogger("rag").setLevel(logging.INFO)

app = typer.Typer(
    name="pr-review",
    help="AI-powered PR reviewer that checks coding standards, architecture, and security.",
    add_completion=False,
    no_args_is_help=True,
)

console = Console(stderr=True)  # status messages go to stderr; review output goes to stdout


@app.callback()
def _root() -> None:
    """AI-powered PR reviewer.

    To review a pull request, run:

        python -m cli review --pr-url https://github.com/owner/repo/pull/42
    """


@app.command()
def review(
    pr_url: Annotated[str, typer.Option("--pr-url", "-p", help="Full GitHub PR URL, e.g. https://github.com/owner/repo/pull/42")],
    output: Annotated[
        list[str],
        typer.Option(
            "--output", "-o",
            help="Output target(s): console, html, github. Can be specified multiple times.",
        ),
    ] = ["console", "html"],
) -> None:
    """Review a GitHub PR against coding standards, architectural guidelines, and security rules.

    Examples:\n
        python -m cli review --pr-url https://github.com/owner/repo/pull/42\n
        python -m cli review --pr-url <url> --output console --output github\n
        python -m cli review --pr-url <url> --output console --output html --output github
    """
    # Validate output targets before doing any work
    valid_targets = {"console", "html", "github"}
    invalid = set(output) - valid_targets
    if invalid:
        console.print(
            f"[bold red]Error:[/bold red] Unknown output target(s): {', '.join(invalid)}.\n"
            f"Valid options are: {', '.join(sorted(valid_targets))}",
            highlight=False,
        )
        raise typer.Exit(1)

    console.print(f"[dim]Fetching PR and running review...[/dim]")
    console.print(f"[dim]PR URL: {pr_url}[/dim]")
    console.print(f"[dim]Output targets: {', '.join(output)}[/dim]\n")

    # Rebuild the ChromaDB index if any standards file changed since the last run.
    # No-op (cheap hash check only) when nothing changed.
    from rag.store import ensure_index_is_fresh
    ensure_index_is_fresh()
    console.print()

    # catch_warnings(record=True) replaces showwarning with a silent list collector,
    # bypassing langchain_core's filter override that re-enables this warning at import time.
    with warnings.catch_warnings(record=True):
        from graph.workflow import build_initial_state, get_graph

    initial_state = build_initial_state(pr_url, list(output))
    graph = get_graph()

    try:
        final_state = graph.invoke(initial_state)
    except Exception as e:
        console.print(f"[bold red]Review failed:[/bold red] {e}")
        raise typer.Exit(1)

    # Check for workflow-level errors (e.g. GitHub API failure, PR too large)
    if final_state.get("error"):
        console.print(f"[bold red]Review error:[/bold red] {final_state['error']}")
        raise typer.Exit(1)

    review_result = final_state.get("review")
    if not review_result:
        console.print("[bold red]Unexpected error:[/bold red] Review completed but produced no output.")
        raise typer.Exit(1)

    # Print a brief completion summary to stderr
    if review_result.passed:
        status = "[bold green]PASSED[/bold green]"
    else:
        status = "[bold red]VIOLATIONS FOUND[/bold red]"
    elapsed_str = f" · Completed in {review_result.elapsed_seconds}s" if review_result.elapsed_seconds else ""
    console.print(
        f"\n{status} - "
        f"{review_result.critical_count} criticals, "
        f"{review_result.warning_count} warnings, "
        f"{review_result.suggestion_count} suggestions "
        f"across {review_result.files_reviewed} files."
        f"{elapsed_str}"
    )

    # Exit with code 1 if there are critical findings (useful for CI pipelines)
    if not review_result.passed:
        raise typer.Exit(1)


if __name__ == "__main__":
    app()
