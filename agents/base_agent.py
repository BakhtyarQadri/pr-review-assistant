"""Shared LLM call logic reused by all three specialist review agents."""

from __future__ import annotations

import logging
import os
import re
import threading
from functools import lru_cache

from rich.console import Console
from output.models import Category, Finding, Severity
from rag.retriever import RetrievedRule

logger = logging.getLogger(__name__)

# Progress output goes to stderr so it doesn't interfere with piped stdout output.
_progress_console = Console(stderr=True, highlight=False)

# Guards progress lines — keeps per-agent lines from interleaving when concurrency > 1.
_print_lock = threading.Lock()

# Fixed-width labels for aligned progress output (width = len("architecture_agent")).
_CATEGORY_PROGRESS = {
    Category.CODING_STANDARDS: "code_agent        ",
    Category.ARCHITECTURE:     "architecture_agent",
    Category.SECURITY:         "security_agent    ",
}

# Maps Category enum to the ChromaDB collection name used for semantic severity lookup.
_CATEGORY_COLLECTION = {
    Category.CODING_STANDARDS: "coding_standards",
    Category.ARCHITECTURE:     "architecture",
    Category.SECURITY:         "security",
}


def format_rules(rules: list[RetrievedRule]) -> str:
    """Format retrieved rule chunks into a readable block for the model prompt."""
    if not rules:
        return "No specific rules retrieved."
    return "\n\n".join(f"[{r.severity}]\n{r.text}" for r in rules)


def _annotate_diff_with_line_numbers(diff: str) -> str:
    """Pre-compute new-file line numbers for every line in a unified diff.

    Transforms raw unified diff so each line carries an explicit new-file line
    number prefix. This removes the need for the LLM to parse @@ headers and
    count offsets itself — a task LLMs do unreliably.

    Output format:
        [L27]  @PostMapping          <- context line at new-file line 27
        [-]   -old code removed      <- removed line, has no new-file number
        [L28]+ new code added        <- added line at new-file line 28

    @@ hunk headers and --- / +++ file headers are passed through unchanged.
    """
    result = []
    new_line = 0

    for line in diff.splitlines():
        if line.startswith("@@"):
            m = re.match(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,\d+)? @@", line)
            if m:
                new_line = int(m.group(1))
            result.append(line)
        elif line.startswith("+++") or line.startswith("---"):
            result.append(line)
        elif line.startswith("+"):
            result.append(f"[L{new_line}]+ {line[1:]}")
            new_line += 1
        elif line.startswith("-"):
            result.append(f"[-]  {line[1:]}")
        elif line.startswith("\\"):
            # "\ No newline at end of file" marker — pass through as-is
            result.append(line)
        else:
            result.append(f"[L{new_line}]  {line}")
            new_line += 1

    return "\n".join(result)


def _strip_rule_prefix(text: str) -> str:
    """Remove the leading severity badge that standards files embed in rule text.

    Standards files format rules as '- [🔴 CRITICAL]   Rule text here'.
    The LLM copies this verbatim, so the badge arrives in rule_violated.
    Stripping it here keeps the data model clean — severity is already a
    typed field on Finding and is shown separately in every output format.
    """
    return re.sub(r'^\s*[-*]?\s*\[[^\]]*\]\s*', '', text).strip()


def _word_set(text: str) -> set[str]:
    """Lowercase word set with punctuation stripped for robust text matching."""
    return set(re.sub(r'[^\w\s]', '', text.lower()).split())


def _find_best_rule(query: str, retrieved_rules: list) -> tuple:
    """Return (best_rule, best_sim) using normalized Jaccard word overlap.

    Returns (None, 0.0) when retrieved_rules is empty or query is blank.
    Used as a fallback when the semantic lookup fails or is unavailable.
    """
    if not retrieved_rules or not query.strip():
        return None, 0.0

    query_words = _word_set(query)
    best_rule, best_sim = None, 0.0

    for rule in retrieved_rules:
        rule_words = _word_set(rule.text)
        inter = len(query_words & rule_words)
        union = len(query_words | rule_words)
        sim = inter / union if union else 0.0
        if sim > best_sim:
            best_sim, best_rule = sim, rule

    return best_rule, best_sim


def _resolve_severity(rule_violated: str, retrieved_rules: list) -> Severity:
    """Resolve severity via Jaccard word-overlap against retrieved rules."""
    best_rule, best_sim = _find_best_rule(rule_violated, retrieved_rules)
    if best_rule and best_sim >= 0.2:
        return Severity(best_rule.severity)
    return Severity.WARNING


def _resolve_severity_semantic(query: str, collection: str) -> Severity | None:
    """Resolve severity via ChromaDB embedding similarity — survives LLM paraphrasing.

    Called only when Jaccard word-overlap fails (best_sim < 0.2), so the embedding
    cost is incurred only for the minority of findings where the LLM paraphrased
    the rule text instead of copying it verbatim.

    Returns None on any failure so callers can fall back without disruption.
    """
    try:
        from rag.retriever import retrieve
        rules = retrieve(query, collection, top_k=1)
        # cosine distance: 0 = identical, 1 = orthogonal; < 0.5 is a meaningful match
        if rules and rules[0].score < 0.5:
            return Severity(rules[0].severity)
    except Exception:
        pass
    return None


@lru_cache(maxsize=1)
def _get_provider():
    """Return the configured LLM provider singleton (built once per process).

    Set LLM_PROVIDER in .env to switch providers without changing any other code.
    Currently supported: 'gemini' (default).
    """
    name = os.getenv("LLM_PROVIDER", "gemini").lower()
    if name == "gemini":
        from agents.providers.gemini_provider import GeminiProvider
        return GeminiProvider()
    if name == "anthropic":
        from agents.providers.anthropic_provider import AnthropicProvider
        return AnthropicProvider()
    raise ValueError(
        f"Unknown LLM_PROVIDER '{name}'. "
        f"Supported providers: gemini, anthropic. "
        f"Set LLM_PROVIDER in your .env file."
    )


def call_llm_for_review(
    system_prompt: str,
    file_path: str,
    file_diff: str,
    relevant_rules: str,
    category: Category,
    retrieved_rules: list | None = None,
    file_content: str = "",
) -> list[Finding]:
    """Call the configured LLM provider with a file diff and standards rules, return findings.

    Args:
        system_prompt: Agent-specific instructions describing what to look for.
        file_path: Relative path of the file being reviewed (for Finding.file_path).
        file_diff: The unified diff of the file from GitHub.
        relevant_rules: Pre-retrieved rule chunks from RAG, formatted as a string.
        category: Which standards category these findings belong to.
        file_content: Full file content at PR head for structural context.

    Returns:
        List of Finding objects. Empty list means the file is clean for this category.
    """
    # Pre-annotate the diff with new-file line numbers so the model reads [L30]
    # directly instead of computing offsets from @@ headers (which it does unreliably).
    annotated_diff = _annotate_diff_with_line_numbers(file_diff)

    parts = [f"## File: {file_path}\n\n"]
    if file_content:
        is_truncated = "more lines not shown]" in file_content
        content_header = (
            "### Full File Content (first 60 lines only — file is larger)"
            if is_truncated
            else "### Full File Content"
        )
        parts.append(
            f"{content_header}\n"
            f"```\n{file_content}\n```\n\n"
        )
    parts.append(
        f"### Relevant Standards Rules\n{relevant_rules}\n\n"
        f"### File Diff\n```diff\n{annotated_diff}\n```\n\n"
        "Review the diff above against the rules. "
        "Use the Full File Content (when provided) to understand the complete file structure. "
        "Report every violation you find in the added lines."
    )
    user_message = "".join(parts)

    progress_label = _CATEGORY_PROGRESS[category]
    filename = file_path.split("/")[-1].split("\\")[-1]

    findings_raw = _get_provider().call_review(system_prompt, user_message)
    results = _parse_findings(findings_raw, file_path, category, retrieved_rules or [])

    count = len(results)
    count_str = f"[yellow]{count} finding{'s' if count != 1 else ''}[/yellow]" if count else "[green]clean[/green]"
    with _print_lock:
        _progress_console.print(f"  [green]✓[/green]  [bold]{progress_label}[/bold]  [cyan]{filename}[/cyan]  —  {count_str}")

    return results


def _parse_findings(
    findings_raw: list[dict],
    file_path: str,
    category: Category,
    retrieved_rules: list | None = None,
) -> list[Finding]:
    """Convert raw findings dicts from the LLM into validated Finding objects.

    Severity resolution order (always reads from the standards file):
      1. Jaccard word-overlap against retrieved_rules — fast, no I/O, works when
         the LLM copies the rule VERBATIM as instructed.
      2. Semantic ChromaDB lookup — embedding similarity search; only runs when
         Jaccard fails (LLM paraphrased). Ensures severity still comes from the
         stored rule, not a hardcoded default.
      3. WARNING — absolute last resort when both lookups fail.

    Args:
        findings_raw: Raw findings dicts returned by the provider's call_review().
        file_path: Injected into every Finding.
        category: Injected into every Finding.
        retrieved_rules: The RetrievedRule objects used for this review call.
    """
    collection = _CATEGORY_COLLECTION.get(category)
    findings: list[Finding] = []

    for raw in findings_raw:
        try:
            line_start = raw.get("line_start")
            line_end = raw.get("line_end")

            query = f"{raw.get('rule_violated', '')} {raw.get('issue', '')}"

            # 1. Jaccard — fast, no I/O; reliable when LLM copies rule verbatim.
            best_rule, best_sim = _find_best_rule(query, retrieved_rules or [])
            if best_rule and best_sim >= 0.2:
                severity = Severity(best_rule.severity)
            else:
                # 2. Semantic — embedding search; handles paraphrased rule text.
                severity = _resolve_severity_semantic(query, collection) if collection else None
                if severity is None:
                    logger.debug(
                        "severity fallback to WARNING (best_sim=%.2f): %r",
                        best_sim, raw.get("rule_violated", "")[:60],
                    )
                    severity = Severity.WARNING

            finding = Finding(
                file_path=file_path,
                line_start=int(line_start) if line_start is not None else None,
                line_end=int(line_end) if line_end is not None else None,
                severity=severity,
                category=category,
                rule_violated=_strip_rule_prefix(str(raw["rule_violated"])),
                issue=str(raw["issue"]),
                suggested_fix=str(raw["suggested_fix"]),
            )
            findings.append(finding)
        except Exception as e:
            logger.debug("Skipping malformed finding for %s: %s", file_path, e)

    return findings


def call_llm_for_summary(
    pr_title: str,
    all_findings: list[Finding],
    files_reviewed: int,
) -> str:
    """Generate a concise 2-3 sentence PR review summary using the configured LLM.

    Uses the same provider, semaphore, retry logic, and temperature=0 as
    call_llm_for_review — so summary output is deterministic and robust.
    """
    if not all_findings:
        return (
            f"This PR looks clean! All {files_reviewed} reviewed file(s) "
            f"pass the coding standards, architectural guidelines, and security checks."
        )

    critical_count = sum(1 for f in all_findings if f.severity == Severity.CRITICAL)
    warning_count = sum(1 for f in all_findings if f.severity == Severity.WARNING)

    shown = all_findings[:10]
    finding_lines = "\n".join(
        f"- [{f.severity.value}] {f.file_path}: {f.issue}" for f in shown
    )
    if len(all_findings) > 10:
        finding_lines += f"\n... and {len(all_findings) - 10} more findings."

    prompt = (
        f"Write a concise 2-3 sentence summary of this PR review. "
        f"The PR is titled: '{pr_title}'. "
        f"It has {critical_count} critical issues and {warning_count} warnings. "
        f"Top findings:\n{finding_lines}\n\n"
        f"Be direct and professional. Mention the most important concerns."
    )

    return _get_provider().call_text(prompt, max_tokens=300)
