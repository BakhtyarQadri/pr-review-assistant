"""Two-tier file filter — decides which agents review each file in a PR.

HOW TO CUSTOMISE
────────────────
Tier 1  _SKIP_ALL_EXTENSIONS
    File extensions that no agent should ever review (docs, binaries, generated).
    ► Add/remove extensions here.

Tier 1  _SKIP_ALL_NAME_SUFFIXES
    Name-pattern fallback for lock files that don't use a .lock extension
    (e.g. package-lock.json). Uses suffix matching, not exact filename —
    so it stays generic across ecosystems without enumerating every tool.
    ► Add/remove suffixes here.

Tier 2  _SKIP_CODE_AGENT_EXTENSIONS
    Files that skip code_agent (no logic to review) but still go to
    architecture_agent and security_agent (infra context + secret detection).
    ► Add/remove extensions here.

Everything else → all three agents.
"""

from __future__ import annotations

# ── Tier 1: skip ALL agents ────────────────────────────────────────────────────

_SKIP_ALL_EXTENSIONS: set[str] = {
    # documentation
    ".md", ".txt", ".rst", ".adoc",
    # binary / media
    ".png", ".jpg", ".jpeg", ".gif", ".svg", ".ico",
    ".pdf", ".zip",
    # compiled output — not human-readable, reviewing diffs is meaningless
    ".class", ".jar", ".war",        # JVM (Java, Kotlin, Scala)
    ".pyc", ".pyd", ".pyo",          # Python bytecode
    ".exe", ".dll", ".so", ".dylib", # native binaries / shared libraries
    ".o", ".obj",                    # object files (C, C++, Rust, etc.)
    # lock files (extension-based — covers yarn.lock, poetry.lock, Cargo.lock, etc.)
    ".lock",
    # source maps / minified output
    ".map",
}

# Suffix patterns (case-insensitive) for lock files that embed .json/.xml extension.
# Suffix matching is more generic than exact filenames — new ecosystems are covered
# automatically as long as they follow the "-lock.<ext>" or ".lock.<ext>" convention.
_SKIP_ALL_NAME_SUFFIXES: set[str] = {
    "-lock.json",    # package-lock.json (npm), npm-shrinkwrap.json
    ".lock.json",    # future-proof variant
    "-lock.xml",     # Maven lock variants
}

# ── Tier 2: skip code_agent only ──────────────────────────────────────────────
# Config / data formats contain no executable logic so code_agent adds no value.
# architecture_agent still runs (Dockerfile, compose, CI pipelines are infra).
# security_agent still runs (these files often contain secrets, weak configs).

_SKIP_CODE_AGENT_EXTENSIONS: set[str] = {
    ".json", ".yaml", ".yml",
    ".xml", ".properties",
    ".toml", ".ini", ".conf", ".env",
}


# ── public API ────────────────────────────────────────────────────────────────

def get_relevant_nodes(file_path: str) -> list[str]:
    """Return the LangGraph node names that should review this file.

    Returns an empty list for files that no agent should touch (Tier 1).
    """
    filename = file_path.replace("\\", "/").split("/")[-1].lower()
    ext = ("." + filename.rsplit(".", 1)[-1]) if "." in filename else ""

    # Tier 1 — extension-based skip
    if ext in _SKIP_ALL_EXTENSIONS:
        return []

    # Tier 1 — name-pattern skip (lock files with .json/.xml extension)
    if any(filename.endswith(suffix) for suffix in _SKIP_ALL_NAME_SUFFIXES):
        return []

    # Tier 2 — config/data: architecture + security only
    if ext in _SKIP_CODE_AGENT_EXTENSIONS:
        return ["architecture_review", "security_review"]

    # All other files — all three agents
    return ["coding_standards_review", "architecture_review", "security_review"]
