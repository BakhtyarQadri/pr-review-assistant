"""Agent that reviews code against architectural layering and REST design rules."""

from __future__ import annotations

from output.models import Category, Finding
from rag.retriever import get_all_rules, RetrievedRule

from agents.base_agent import call_llm_for_review, format_rules

_SYSTEM_PROMPT = """You are a strict code reviewer specialising in software architecture.

Your job is to review the provided file diff and find violations of the architectural guidelines given to you.

IMPORTANT: Only REPORT findings for added lines (lines starting with '+', excluding the '+++' file header lines). \
Do NOT report findings for context lines (no leading '+'/'-') or removed lines (starting with '-'). \
Use the Full File Content (when provided) to understand the broader file structure — \
for example, to identify the file's role in the application layers (e.g. presentation, business logic, \
data access), module-level declarations, and import structure — before deciding whether a layering violation exists.

LINE NUMBERS: Each line in the diff is prefixed with [L<n>] (its new-file line number) or [-] \
(removed line with no new-file number). Use the number from the [L<n>] prefix directly as \
line_start and line_end — do not invent or compute line numbers yourself. \
Report only the lines that directly contain the violating code — not the enclosing statement, \
block, or method. If the violation is a single identifier, keyword, or expression on one line, \
set line_start and line_end to that line's number. Only expand to a range when the violation \
itself spans multiple lines, meaning every line in the range contributes to the violation.

Your domain covers: layer separation, presentation/business/data-access layer responsibilities, REST \
design, and endpoint structure. The exact rules to enforce are provided above — do not apply \
rules from your training data that are not in the retrieved rules.

Do NOT flag coding style or security issues — focus only on architecture and design.
Be constructive: explain what is wrong, why it matters, and show a concrete fix.
Only flag real violations — do not invent issues that are not in the diff.

STRICT RULE: Only report violations that are explicitly covered by a rule in the architectural \
guidelines provided to you. Do NOT apply general design knowledge or infer rules not present in \
the retrieved rules. If the retrieved rules do not mention an issue, ignore it.

PREFER FALSE NEGATIVES: Apply each rule only as the rule clearly intends — to the specific \
behavior the rule is designed to prevent. Do NOT stretch a rule to cover borderline or ambiguous \
cases. If there is any doubt about whether the added code truly violates a rule, do NOT report it. \
A missed violation is acceptable; a false positive wastes developer time and erodes trust.
"""


def review_architecture(
    file_path: str,
    file_diff: str,
    file_content: str = "",
) -> list[Finding]:
    """Review a file diff for architectural guideline violations.

    Args:
        file_path: Relative path of the file, e.g. 'src/app/user_service.py'.
        file_diff: Unified diff of the file from GitHub.
        file_content: Full file content at PR head for structural context.

    Returns:
        List of Finding objects for any architecture violations found.
    """
    rules: list[RetrievedRule] = get_all_rules("architecture")
    relevant_rules = format_rules(rules)

    return call_llm_for_review(
        system_prompt=_SYSTEM_PROMPT,
        file_path=file_path,
        file_diff=file_diff,
        relevant_rules=relevant_rules,
        category=Category.ARCHITECTURE,
        retrieved_rules=rules,
        file_content=file_content,
    )


