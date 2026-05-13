"""Jinja2 HTML report generator for PR review results."""

from __future__ import annotations

import logging
from pathlib import Path

from jinja2 import Environment, FileSystemLoader

from output.models import PRReview

logger = logging.getLogger(__name__)

# Paths anchored to project root so reports land in the right place regardless
# of which directory the CLI or webhook server is launched from.
_TEMPLATES_DIR = Path(__file__).parent.parent / "templates"
_DEFAULT_REPORTS_DIR = Path(__file__).parent.parent / "reports"

# Built once at import time — reused across all renders (CLI once, webhook many times).
_jinja_env = Environment(
    loader=FileSystemLoader(str(_TEMPLATES_DIR)),
    autoescape=True,  # prevents XSS if user-controlled strings end up in the report
)


def render_html_report(review: PRReview) -> str:
    """Render the review as an HTML string using the Jinja2 template.

    Args:
        review: The completed PRReview to render.

    Returns:
        Full HTML document as a string.
    """
    template = _jinja_env.get_template("report.html.j2")
    return template.render(review=review)


def save_html_report(review: PRReview, output_dir: str | Path | None = None) -> Path:
    """Save the HTML report to a file and return the file path.

    Filename format: review_<owner>_<repo>_<pr_number>.html
    Example: review_acme_backend_42.html

    Args:
        review: The completed PRReview to save.
        output_dir: Directory to save the file in. Defaults to the current directory.

    Returns:
        Path to the saved HTML file.
    """
    output_dir = Path(output_dir) if output_dir is not None else _DEFAULT_REPORTS_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    # Replace '/' in 'owner/repo' with '_' so the name is filesystem-safe on all platforms
    safe_repo = review.repo.replace("/", "_")
    filename = f"{safe_repo}_pr{review.pr_number}_review.html"
    output_path = output_dir / filename

    html = render_html_report(review)
    output_path.write_text(html, encoding="utf-8")

    logger.info("Report saved to: %s", output_path.resolve())
    return output_path
