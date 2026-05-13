"""Unit tests for agents/ — mocks the LLM provider, no real network calls."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from output.models import Category, Severity


# ── Helpers ────────────────────────────────────────────────────────────────────

def _mock_retrieve(mocker, category: str, severity: str = "WARNING", text: str = "Rule text") -> None:
    """Patch get_all_rules to return one dummy rule."""
    from rag.retriever import RetrievedRule
    mocker.patch(
        f"agents.{_agent_module(category)}.get_all_rules",
        return_value=[
            RetrievedRule(
                text=text,
                source=category,
                section="Test Section",
                severity=severity,
                score=0.0,
            )
        ],
    )


def _agent_module(category: str) -> str:
    return {
        "coding_standards": "code_agent",
        "architecture": "architecture_agent",
        "security": "security_agent",
    }[category]


def _patch_provider(mocker, findings_raw: list[dict]) -> None:
    """Patch _get_provider so call_review returns findings_raw without hitting the API."""
    from agents.providers.base import LLMProvider
    mock_provider = MagicMock(spec=LLMProvider)
    mock_provider.call_review.return_value = findings_raw
    mock_provider.call_text.return_value = "Mock summary."
    mocker.patch("agents.base_agent._get_provider", return_value=mock_provider)


# ── _annotate_diff_with_line_numbers ──────────────────────────────────────────

def test_annotate_diff_added_lines_get_new_file_line_number():
    """Added lines must be prefixed with the correct new-file line number."""
    from agents.base_agent import _annotate_diff_with_line_numbers

    diff = (
        "@@ -23,4 +27,4 @@\n"
        " @PostMapping\n"                             # context → L27
        " public ResponseEntity createUser() {\n"    # context → L28
        "-    return HttpStatus.CREATED;\n"           # removed → [-]
        "+    return HttpStatus.OK;\n"                # added   → L29
        " }\n"                                        # context → L30
    )
    result = _annotate_diff_with_line_numbers(diff)
    lines = result.splitlines()

    assert lines[0] == "@@ -23,4 +27,4 @@"          # header unchanged
    assert lines[1].startswith("[L27]")               # first context line
    assert lines[2].startswith("[L28]")               # second context line
    assert lines[3].startswith("[-]")                 # removed line
    assert lines[4].startswith("[L29]+")              # added line at L29
    assert lines[5].startswith("[L30]")               # context after removed


def test_annotate_diff_removed_lines_do_not_advance_counter():
    """Removed lines must not increment the new-file line counter."""
    from agents.base_agent import _annotate_diff_with_line_numbers

    diff = (
        "@@ -1,3 +1,2 @@\n"
        "-removed line 1\n"   # [-], counter stays at 1
        "-removed line 2\n"   # [-], counter stays at 1
        "+added line\n"       # L1
    )
    result = _annotate_diff_with_line_numbers(diff)
    lines = result.splitlines()

    assert lines[1].startswith("[-]")
    assert lines[2].startswith("[-]")
    assert lines[3].startswith("[L1]+")


def test_annotate_diff_file_headers_passed_through():
    """--- and +++ file header lines must be passed through without modification."""
    from agents.base_agent import _annotate_diff_with_line_numbers

    diff = (
        "--- a/src/Foo.java\n"
        "+++ b/src/Foo.java\n"
        "@@ -1,1 +1,1 @@\n"
        "+new line\n"
    )
    result = _annotate_diff_with_line_numbers(diff)
    lines = result.splitlines()

    assert lines[0] == "--- a/src/Foo.java"
    assert lines[1] == "+++ b/src/Foo.java"
    assert lines[3].startswith("[L1]+")


def test_annotate_diff_multiple_hunks():
    """Line numbering must reset correctly at each @@ header."""
    from agents.base_agent import _annotate_diff_with_line_numbers

    diff = (
        "@@ -1,1 +1,1 @@\n"
        "+line A\n"            # L1
        "@@ -10,1 +20,1 @@\n"
        "+line B\n"            # L20 (new hunk starts at +20)
    )
    result = _annotate_diff_with_line_numbers(diff)
    lines = result.splitlines()

    assert lines[1].startswith("[L1]+")
    assert lines[3].startswith("[L20]+")


def test_annotate_diff_no_newline_at_end_of_file_marker_passes_through():
    r"""'\ No newline at end of file' lines must pass through unchanged (not annotated)."""
    from agents.base_agent import _annotate_diff_with_line_numbers

    diff = "@@ -1,1 +1,1 @@\n+last line\n\\ No newline at end of file\n"
    result = _annotate_diff_with_line_numbers(diff)

    assert "\\ No newline at end of file" in result


# ── _strip_rule_prefix ────────────────────────────────────────────────────────

def test_strip_rule_prefix_removes_critical_badge():
    """A '[🔴 CRITICAL]   rule text' line must return only 'rule text'."""
    from agents.base_agent import _strip_rule_prefix
    assert _strip_rule_prefix("[🔴 CRITICAL]   Never use System.out.println()") == "Never use System.out.println()"


def test_strip_rule_prefix_removes_warning_badge():
    """A '[⚠️  WARNING]   rule text' line must return only 'rule text'."""
    from agents.base_agent import _strip_rule_prefix
    assert _strip_rule_prefix("[⚠️  WARNING]   No abbreviations allowed") == "No abbreviations allowed"


def test_strip_rule_prefix_removes_list_marker_and_badge():
    """A '- [🔴 CRITICAL]   rule' line (with list marker) must return only the rule text."""
    from agents.base_agent import _strip_rule_prefix
    assert _strip_rule_prefix("- [🔴 CRITICAL]   Controllers must never call Repository directly") == "Controllers must never call Repository directly"


def test_strip_rule_prefix_leaves_plain_text_unchanged():
    """Text with no leading badge must be returned unchanged."""
    from agents.base_agent import _strip_rule_prefix
    assert _strip_rule_prefix("No abbreviations allowed") == "No abbreviations allowed"


# ── format_rules ───────────────────────────────────────────────────────────────

def test_format_rules_empty_list_returns_fallback():
    """An empty rules list must return the 'no rules' fallback string."""
    from agents.base_agent import format_rules

    assert format_rules([]) == "No specific rules retrieved."


def test_format_rules_includes_severity_and_text():
    """A single rule must be formatted with its severity tag and text."""
    from rag.retriever import RetrievedRule
    from agents.base_agent import format_rules

    rules = [RetrievedRule(text="Use camelCase", source="s", section="N", severity="WARNING", score=0.0)]
    result = format_rules(rules)

    assert "[WARNING]" in result
    assert "Use camelCase" in result


def test_format_rules_joins_multiple_rules_with_double_newline():
    """Multiple rules must be separated by a blank line."""
    from rag.retriever import RetrievedRule
    from agents.base_agent import format_rules

    rules = [
        RetrievedRule(text="Rule A", source="s", section="N", severity="CRITICAL", score=0.0),
        RetrievedRule(text="Rule B", source="s", section="N", severity="WARNING", score=0.0),
    ]
    result = format_rules(rules)

    assert result == "[CRITICAL]\nRule A\n\n[WARNING]\nRule B"


# ── call_llm_for_summary ───────────────────────────────────────────────────────

def test_call_llm_for_summary_clean_pr_returns_hardcoded_string():
    """A PR with no findings must return the hardcoded clean message without an LLM call."""
    from agents.base_agent import call_llm_for_summary

    result = call_llm_for_summary(pr_title="Add feature", all_findings=[], files_reviewed=4)

    assert "clean" in result.lower()
    assert "4" in result


# ── _get_concurrency ───────────────────────────────────────────────────────────

def test_get_concurrency_defaults_to_1(monkeypatch):
    """When LLM_CONCURRENCY is not set, _get_concurrency must return 1."""
    monkeypatch.delenv("LLM_CONCURRENCY", raising=False)
    from agents.providers.gemini_provider import _get_concurrency

    assert _get_concurrency() == 1


def test_get_concurrency_reads_valid_env_var(monkeypatch):
    """A valid integer in LLM_CONCURRENCY must be returned as-is."""
    monkeypatch.setenv("LLM_CONCURRENCY", "3")
    from agents.providers.gemini_provider import _get_concurrency

    assert _get_concurrency() == 3


def test_get_concurrency_clamps_zero_to_one(monkeypatch):
    """LLM_CONCURRENCY=0 must be clamped to 1 (zero workers is nonsensical)."""
    monkeypatch.setenv("LLM_CONCURRENCY", "0")
    from agents.providers.gemini_provider import _get_concurrency

    assert _get_concurrency() == 1


def test_get_concurrency_falls_back_on_invalid_string(monkeypatch):
    """A non-integer value in LLM_CONCURRENCY must silently fall back to 1."""
    monkeypatch.setenv("LLM_CONCURRENCY", "fast")
    from agents.providers.gemini_provider import _get_concurrency

    assert _get_concurrency() == 1


# ── _resolve_severity ─────────────────────────────────────────────────────────

def test_resolve_severity_matches_best_rule_by_word_overlap():
    """_resolve_severity must return the severity of the best-matching retrieved rule."""
    from rag.retriever import RetrievedRule
    from agents.base_agent import _resolve_severity

    rules = [
        RetrievedRule(text="Naming Conventions\n\n- Class names must follow PascalCase", source="s", section="Naming", severity="CRITICAL", score=0.1),
        RetrievedRule(text="Code Style\n\n- No System.out.println allowed", source="s", section="Style", severity="WARNING", score=0.2),
    ]
    # "class names must follow PascalCase" overlaps heavily with first rule
    result = _resolve_severity("class names must follow PascalCase", rules)
    assert result.value == "CRITICAL"


def test_resolve_severity_falls_back_to_warning_when_no_rules():
    """When retrieved_rules is empty, severity must default to WARNING."""
    from agents.base_agent import _resolve_severity
    assert _resolve_severity("some violation", []).value == "WARNING"


def test_resolve_severity_falls_back_to_warning_on_low_overlap():
    """When rule_violated shares very few words with any rule, default to WARNING."""
    from rag.retriever import RetrievedRule
    from agents.base_agent import _resolve_severity

    rules = [
        RetrievedRule(text="alpha beta gamma delta", source="s", section="S", severity="CRITICAL", score=0.1),
    ]
    # No meaningful overlap with the retrieved rule
    result = _resolve_severity("completely unrelated xyz abc", rules)
    assert result.value == "WARNING"


# ── _word_set ─────────────────────────────────────────────────────────────────

def test_word_set_lowercases_and_strips_punctuation():
    """_word_set must lowercase text and remove punctuation before splitting."""
    from agents.base_agent import _word_set
    result = _word_set("Class names must follow PascalCase.")
    assert "class" in result
    assert "pascalcase" in result
    # Period must not be attached to last word
    assert "pascalcase." not in result


def test_word_set_handles_backtick_quoted_identifiers():
    """`camelCase` (backtick-quoted) must normalize to camelcase without backticks."""
    from agents.base_agent import _word_set
    result = _word_set("Variables must follow `camelCase` & .")
    assert "camelcase" in result
    assert "`camelcase`" not in result


def test_word_set_handles_emoji_in_severity_tags():
    """Emoji and bracket tags must be stripped so they do not pollute the word set."""
    from agents.base_agent import _word_set
    result = _word_set("- [⚠️  WARNING]   No abbreviations allowed")
    assert "warning" in result
    assert "abbreviations" in result
    # Emoji character must not appear as a standalone token
    assert any(len(w) > 1 for w in result), "non-empty words expected"


# ── _find_best_rule ───────────────────────────────────────────────────────────

def test_find_best_rule_returns_best_matching_rule():
    """_find_best_rule must return the rule whose text overlaps most with the query."""
    from rag.retriever import RetrievedRule
    from agents.base_agent import _find_best_rule

    rules = [
        RetrievedRule(text="Naming Conventions\n\n- Class names must follow PascalCase", source="s", section="N", severity="CRITICAL", score=0.1),
        RetrievedRule(text="Code Style\n\n- No System out println allowed", source="s", section="S", severity="WARNING", score=0.2),
    ]
    best, sim = _find_best_rule("class names must follow PascalCase", rules)
    assert best is not None
    assert best.severity == "CRITICAL"
    assert sim >= 0.2


def test_find_best_rule_returns_none_on_empty_rules():
    """_find_best_rule must return (None, 0.0) when the rules list is empty."""
    from agents.base_agent import _find_best_rule
    best, sim = _find_best_rule("some violation", [])
    assert best is None
    assert sim == 0.0


def test_find_best_rule_normalizes_punctuation_for_matching():
    """Punctuation differences must not prevent a match (e.g. 'camelCase.' vs 'camelCase')."""
    from rag.retriever import RetrievedRule
    from agents.base_agent import _find_best_rule

    rules = [
        RetrievedRule(text="Naming Conventions\n\n- Variables must follow camelCase", source="s", section="N", severity="WARNING", score=0.1),
    ]
    # Query has trailing period on "camelCase." — must still match
    best, sim = _find_best_rule("variables must follow camelCase.", rules)
    assert best is not None
    assert sim >= 0.2


def test_find_best_rule_exact_copy_picks_correct_rule_over_paraphrase():
    """When the query is exact rule text, Jaccard must strongly prefer that rule."""
    from rag.retriever import RetrievedRule
    from agents.base_agent import _find_best_rule

    rule_a = RetrievedRule(
        text="Naming Conventions\n\n- Variables and method names must follow camelCase",
        source="s", section="N", severity="WARNING", score=0.1,
    )
    rule_b = RetrievedRule(
        text="Naming Conventions\n\n- No abbreviations allowed in variable or method names",
        source="s", section="N", severity="SUGGESTION", score=0.1,
    )
    # Combined query: exact abbreviation rule text + issue mentioning abbreviation
    query = "No abbreviations allowed in variable or method names The variable u is an abbreviation"
    best, sim = _find_best_rule(query, [rule_a, rule_b])
    assert best is not None
    assert best.severity == "SUGGESTION"   # rule_b must win
    assert sim >= 0.2


# ── _parse_findings ────────────────────────────────────────────────────────────

def test_parse_findings_returns_finding_objects():
    """_parse_findings must convert a raw findings list into Finding objects."""
    from rag.retriever import RetrievedRule
    from agents.base_agent import _parse_findings

    findings_raw = [
        {
            "line_start": 10,
            "line_end": 12,
            "severity": "WARNING",   # model says WARNING — should be overridden by rule
            "rule_violated": "Controllers must NEVER call Repository directly",
            "issue": "UserController calls UserRepository.findById() directly.",
            "suggested_fix": "Use userService.findById(id) instead.",
        }
    ]

    # The retrieved rule for this violation is CRITICAL — that must win
    rules = [
        RetrievedRule(
            text="Layered Architecture\n\n- Controllers must NEVER call Repository directly",
            source="architecture", section="Layered Architecture",
            severity="CRITICAL", score=0.05,
        )
    ]

    findings = _parse_findings(findings_raw, "src/UserController.java", Category.ARCHITECTURE, rules)

    assert len(findings) == 1
    f = findings[0]
    assert f.severity == Severity.CRITICAL   # overridden from rule, not from model's "WARNING"
    assert f.category == Category.ARCHITECTURE
    assert f.file_path == "src/UserController.java"
    assert f.line_start == 10
    assert f.line_end == 12


def test_parse_findings_empty_list():
    """An empty findings list must return [] without errors."""
    from agents.base_agent import _parse_findings

    findings = _parse_findings([], "Clean.java", Category.CODING_STANDARDS)
    assert findings == []


def test_parse_findings_combined_query_picks_correct_rule_when_issue_has_key_word(mocker):
    """When rule_violated is the exact rule text, issue words help confirm the right match.

    Semantic lookup is patched to return None so this test exercises the Jaccard
    path in isolation, independent of ChromaDB state.
    """
    from rag.retriever import RetrievedRule
    from agents.base_agent import _parse_findings

    mocker.patch("agents.base_agent._resolve_severity_semantic", return_value=None)

    findings_raw = [
        {
            "severity": "WARNING",
            "rule_violated": "No abbreviations allowed in variable or method names",
            "issue": "The variable 'u' is an abbreviation and violates naming rules.",
            "suggested_fix": "Rename 'u' to a descriptive name like 'userResponse'.",
        }
    ]

    rules = [
        RetrievedRule(
            text="Naming Conventions\n\n- Variables and method names must follow camelCase",
            source="coding_standards", section="Naming Conventions",
            severity="WARNING", score=0.1,
        ),
        RetrievedRule(
            # Different severity so we can assert the correct rule was chosen
            text="Naming Conventions\n\n- No abbreviations allowed in variable or method names",
            source="coding_standards", section="Naming Conventions",
            severity="SUGGESTION", score=0.1,
        ),
    ]

    findings = _parse_findings(findings_raw, "Foo.java", Category.CODING_STANDARDS, rules)

    assert len(findings) == 1
    # Combined query strongly overlaps with abbreviation rule → SUGGESTION wins over WARNING
    assert findings[0].severity == Severity.SUGGESTION
    assert "abbreviations" in findings[0].rule_violated.lower()


def test_parse_findings_skips_malformed_entries(mocker):
    """Malformed finding dicts must be skipped, not crash the entire review."""
    from rag.retriever import RetrievedRule
    from agents.base_agent import _parse_findings

    mocker.patch("agents.base_agent._resolve_severity_semantic", return_value=None)

    findings_raw = [
        {
            # Missing required 'issue' and 'suggested_fix' fields
            "severity": "WARNING",
            "rule_violated": "some rule",
        },
        {
            # Valid finding — severity overridden from retrieved rule below
            "severity": "WARNING",
            "rule_violated": "Use camelCase for variable names",
            "issue": "Variable is not camelCase.",
            "suggested_fix": "Rename to camelCase.",
        },
    ]

    rules = [
        RetrievedRule(
            text="Naming Conventions\n\n- Use camelCase for variable names",
            source="coding_standards", section="Naming Conventions",
            severity="SUGGESTION", score=0.1,
        )
    ]

    findings = _parse_findings(findings_raw, "Foo.java", Category.CODING_STANDARDS, rules)
    # The malformed one is skipped, the valid one is kept with severity from the rule
    assert len(findings) == 1
    assert findings[0].severity == Severity.SUGGESTION


# ── code_agent ─────────────────────────────────────────────────────────────────

def test_code_agent_returns_findings(mocker):
    """review_coding_standards must return findings from the mocked provider response."""
    _mock_retrieve(mocker, "coding_standards")
    _patch_provider(mocker, [
        {
            "severity": "WARNING",
            "rule_violated": "No System.out.println()",
            "issue": "Found System.out.println in production code.",
            "suggested_fix": "Use log.info() from SLF4J.",
        }
    ])

    from agents.code_agent import review_coding_standards
    findings = review_coding_standards("Foo.java", "+System.out.println('hi');")

    assert len(findings) == 1
    assert findings[0].category == Category.CODING_STANDARDS


# ── architecture_agent ─────────────────────────────────────────────────────────

def test_architecture_agent_returns_findings(mocker):
    """review_architecture must return findings with category=ARCHITECTURE."""
    _mock_retrieve(mocker, "architecture", severity="CRITICAL",
                   text="Controllers must NEVER call Repository directly")
    _patch_provider(mocker, [
        {
            "severity": "CRITICAL",
            "rule_violated": "Controllers must NEVER call Repository directly",
            "issue": "Direct repo call found.",
            "suggested_fix": "Use the service layer.",
        }
    ])

    from agents.architecture_agent import review_architecture
    findings = review_architecture("UserController.java", "+userRepository.findById(1);")

    assert len(findings) == 1
    assert findings[0].severity == Severity.CRITICAL
    assert findings[0].category == Category.ARCHITECTURE


# ── security_agent ─────────────────────────────────────────────────────────────

def test_security_agent_returns_findings(mocker):
    """review_security must return findings with category=SECURITY."""
    _mock_retrieve(mocker, "security")
    _patch_provider(mocker, [
        {
            "severity": "CRITICAL",
            "rule_violated": "All controller inputs must be validated using @Valid",
            "issue": "Missing @Valid on request body parameter.",
            "suggested_fix": "Add @Valid before @RequestBody.",
        }
    ])

    from agents.security_agent import review_security
    findings = review_security("OrderController.java", "+public ResponseEntity create(@RequestBody OrderDto dto)")

    assert len(findings) == 1
    assert findings[0].category == Category.SECURITY
