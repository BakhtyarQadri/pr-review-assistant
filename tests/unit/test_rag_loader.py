"""Unit tests for rag/loader.py — no file system or model dependencies."""

from __future__ import annotations

from pathlib import Path

import pytest

from rag.loader import Chunk, _chunk_markdown, _parse_severity, load_standards


# ── _parse_severity ────────────────────────────────────────────────────────────

def test_parse_severity_detects_critical_emoji():
    assert _parse_severity("- [🔴 CRITICAL] Class names must use PascalCase.") == "CRITICAL"

def test_parse_severity_detects_warning_emoji():
    assert _parse_severity("- [⚠️  WARNING] Variables must use camelCase.") == "WARNING"

def test_parse_severity_detects_suggestion_emoji():
    assert _parse_severity("- [💡 SUGGESTION] Remove commented-out code.") == "SUGGESTION"

def test_parse_severity_defaults_to_warning_when_no_tag():
    assert _parse_severity("- Some rule without a tag.") == "WARNING"


# ── _chunk_markdown ────────────────────────────────────────────────────────────

_SAMPLE_MD = """\
# Coding Standards

## Naming Conventions

- [🔴 CRITICAL]   Class names must follow PascalCase.
- [⚠️  WARNING]   Variables must use camelCase.

## Code Style

- [💡 SUGGESTION] Remove commented-out code.
"""


def test_chunk_markdown_creates_one_chunk_per_rule_line():
    """Each tagged bullet line must produce exactly one chunk."""
    chunks = _chunk_markdown(_SAMPLE_MD, "coding_standards")
    assert len(chunks) == 3


def test_chunk_markdown_parses_severity_per_rule():
    """Severity must be extracted from each rule's inline tag."""
    chunks = _chunk_markdown(_SAMPLE_MD, "coding_standards")
    severities = [c.severity for c in chunks]
    assert severities == ["CRITICAL", "WARNING", "SUGGESTION"]


def test_chunk_markdown_attaches_section_from_nearest_heading():
    """Each chunk's section must match the ## heading above it."""
    chunks = _chunk_markdown(_SAMPLE_MD, "coding_standards")
    assert chunks[0].section == "Naming Conventions"
    assert chunks[1].section == "Naming Conventions"
    assert chunks[2].section == "Code Style"


def test_chunk_markdown_includes_rule_text():
    """Chunk text must contain the rule content."""
    chunks = _chunk_markdown(_SAMPLE_MD, "coding_standards")
    assert "PascalCase" in chunks[0].text
    assert "camelCase" in chunks[1].text
    assert "commented-out" in chunks[2].text


def test_chunk_markdown_attaches_correct_source():
    """source field must match the collection name passed in."""
    chunks = _chunk_markdown(_SAMPLE_MD, "architecture")
    assert all(c.source == "architecture" for c in chunks)


def test_chunk_markdown_assigns_sequential_rule_index():
    """rule_index must be 0-based and sequential."""
    chunks = _chunk_markdown(_SAMPLE_MD, "security")
    assert [c.rule_index for c in chunks] == [0, 1, 2]


def test_chunk_markdown_generates_unique_doc_ids():
    """doc_id must be unique so ChromaDB doesn't overwrite entries."""
    chunks = _chunk_markdown(_SAMPLE_MD, "coding_standards")
    ids = [c.doc_id for c in chunks]
    assert len(ids) == len(set(ids))


def test_chunk_markdown_skips_non_rule_lines():
    """Lines that are not tagged bullet points must not become chunks."""
    md = "## Section\n\nSome prose text.\n\n- [🔴 CRITICAL] Only this is a rule.\n"
    chunks = _chunk_markdown(md, "coding_standards")
    assert len(chunks) == 1
    assert "prose" not in chunks[0].text


def test_chunk_markdown_returns_empty_for_no_rule_lines():
    """A document with no tagged bullet lines must produce zero chunks."""
    md = "# Title\n\n## Section\n\nJust prose, no rules.\n"
    chunks = _chunk_markdown(md, "coding_standards")
    assert chunks == []


# ── load_standards ─────────────────────────────────────────────────────────────

def _write_minimal_standards(directory: Path) -> None:
    for name in ["coding-standards", "architectural-guidelines", "security-checklist"]:
        (directory / f"{name}.md").write_text(
            f"## Rule\n\n- [🔴 CRITICAL] Rule for {name}.\n",
            encoding="utf-8",
        )


def test_load_standards_returns_all_three_collections(tmp_path: Path):
    """load_standards must return chunks for all three collections."""
    _write_minimal_standards(tmp_path)
    result = load_standards(tmp_path)
    assert set(result.keys()) == {"coding_standards", "architecture", "security"}


def test_load_standards_raises_if_file_missing(tmp_path: Path):
    """A clear FileNotFoundError must be raised when a standards file is absent."""
    (tmp_path / "coding-standards.md").write_text("## R\n\n- [🔴 CRITICAL] R.\n", encoding="utf-8")
    (tmp_path / "architectural-guidelines.md").write_text("## R\n\n- [🔴 CRITICAL] R.\n", encoding="utf-8")
    # security-checklist.md is missing
    with pytest.raises(FileNotFoundError, match="security-checklist"):
        load_standards(tmp_path)





def test_load_standards_chunks_contain_text(tmp_path: Path):
    """Chunks from load_standards must have non-empty text."""
    _write_minimal_standards(tmp_path)
    result = load_standards(tmp_path)
    for collection_name, chunks in result.items():
        for chunk in chunks:
            assert chunk.text.strip(), f"Empty chunk in collection '{collection_name}'"
