"""Load and chunk the standards markdown documents into indexable pieces."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path


# Maps filename stem → ChromaDB collection name used throughout the project.
STANDARDS_FILES: dict[str, str] = {
    "coding-standards": "coding_standards",
    "architectural-guidelines": "architecture",
    "security-checklist": "security",
}


@dataclass
class Chunk:
    """A single indexable piece of a standards document — one rule line."""

    text: str
    source: str       # collection name, e.g. "coding_standards"
    section: str      # the ## heading this rule belongs to
    severity: str     # CRITICAL, WARNING, or SUGGESTION — parsed from the rule tag
    rule_index: int   # position within the document (for stable IDs)
    doc_id: str       # unique ID used as ChromaDB document id


def load_standards(standards_dir: str | Path) -> dict[str, list[Chunk]]:
    """Read all standards files and return chunks grouped by collection name."""
    standards_dir = Path(standards_dir)
    result: dict[str, list[Chunk]] = {}

    for filename, collection in STANDARDS_FILES.items():
        filepath = standards_dir / f"{filename}.md"
        if not filepath.exists():
            raise FileNotFoundError(
                f"Standards file not found: {filepath}\n"
                f"Make sure all three files exist in {standards_dir}/"
            )
        chunks = _chunk_markdown(filepath.read_text(encoding="utf-8"), collection)
        result[collection] = chunks

    return result


def _parse_severity(line: str) -> str:
    """Extract CRITICAL, WARNING, or SUGGESTION from a rule line's severity tag.

    Recognises emoji tags (🔴, ⚠️, 💡) and plain-text keywords so the format
    works with or without emoji rendering.
    """
    if "🔴" in line or "CRITICAL" in line.upper():
        return "CRITICAL"
    if "⚠" in line or "WARNING" in line.upper():
        return "WARNING"
    if "💡" in line or "SUGGESTION" in line.upper():
        return "SUGGESTION"
    return "WARNING"  # safe default when no tag is present


def _chunk_markdown(text: str, source: str) -> list[Chunk]:
    """Split a markdown document into one chunk per rule line.

    Only lines that start with '- [' (tagged rule bullets) become chunks.
    Each chunk carries its parent section heading as context so the embedding
    captures both the category and the specific rule.

    Before:  section-level chunks (all rules in a ## block = one chunk)
    Now:     rule-level chunks (each bullet = one chunk with its own severity)

    This gives two benefits:
      1. More precise RAG retrieval — the most relevant individual rule is returned
      2. Deterministic severity — stored in metadata, never guessed by the model
    """
    chunks: list[Chunk] = []
    current_section = "General"
    rule_index = 0

    for line in text.splitlines():
        stripped = line.strip()

        if stripped.startswith("## "):
            current_section = stripped.lstrip("# ").strip()

        elif stripped.startswith("- ["):
            severity = _parse_severity(stripped)
            # Prefix with section so the embedding knows which domain this rule belongs to.
            chunk_text = f"{current_section}\n\n{stripped}"
            chunks.append(
                Chunk(
                    text=chunk_text,
                    source=source,
                    section=current_section,
                    severity=severity,
                    rule_index=rule_index,
                    doc_id=f"{source}_{rule_index}",
                )
            )
            rule_index += 1

    return chunks
