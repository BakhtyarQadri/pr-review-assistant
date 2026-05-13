"""Query the ChromaDB index to fetch the most relevant standards rules for a code snippet."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

from rag.embedder import embed_single
from rag.store import get_collection

# Valid collection names — matches STANDARDS_FILES in loader.py
VALID_CATEGORIES = {"coding_standards", "architecture", "security"}


@dataclass
class RetrievedRule:
    """A standards rule chunk returned by a similarity search."""

    text: str
    source: str
    section: str
    severity: str  # CRITICAL, WARNING, or SUGGESTION — from the standards file, not the model
    score: float   # cosine distance (lower = more similar; 0 = identical)


def retrieve(query: str, category: str, top_k: int = 3) -> list[RetrievedRule]:
    """Find the most relevant rule chunks for a given code snippet or query.

    Used by the MCP get_relevant_standards tool to let callers search rules by
    similarity before deciding whether code violates them.

    Args:
        query: The code diff or snippet to find matching rules for.
        category: Which standards collection to search.
                  Must be one of: 'coding_standards', 'architecture', 'security'.
        top_k: Number of rule chunks to return (default 3).

    Returns:
        List of RetrievedRule objects sorted by relevance (most relevant first).

    Raises:
        ValueError: If category is not one of the three valid values.
    """
    if category not in VALID_CATEGORIES:
        raise ValueError(
            f"Unknown category '{category}'. "
            f"Must be one of: {', '.join(sorted(VALID_CATEGORIES))}"
        )

    collection = get_collection(category)
    query_embedding = embed_single(query)

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(top_k, collection.count()),
        include=["documents", "metadatas", "distances"],
    )

    rules: list[RetrievedRule] = []
    docs = results["documents"][0]
    metas = results["metadatas"][0]
    distances = results["distances"][0]

    for doc, meta, dist in zip(docs, metas, distances):
        rules.append(
            RetrievedRule(
                text=doc,
                source=meta.get("source", ""),
                section=meta.get("section", ""),
                severity=meta.get("severity", "WARNING"),
                score=dist,
            )
        )

    return rules


@lru_cache(maxsize=3)  # one entry per category — rules are stable for the lifetime of a review
def _get_all_rules_cached(category: str) -> tuple[RetrievedRule, ...]:
    """Internal cached implementation. Returns a tuple so the cached object is immutable
    and callers cannot accidentally corrupt the cache by mutating the returned collection."""
    collection = get_collection(category)
    results = collection.get(include=["documents", "metadatas"])

    docs = results.get("documents") or []
    metas = results.get("metadatas") or []

    # Sort by rule_index so rules appear in the same order as the standards file.
    pairs = sorted(zip(docs, metas), key=lambda dm: dm[1].get("rule_index", 0))

    return tuple(
        RetrievedRule(
            text=doc,
            source=meta.get("source", ""),
            section=meta.get("section", ""),
            severity=meta.get("severity", "WARNING"),
            score=0.0,  # no similarity score — full scan, not a query
        )
        for doc, meta in pairs
    )


def get_all_rules(category: str) -> list[RetrievedRule]:
    """Return every rule from a standards category in standards-file order.

    Unlike retrieve(), this does NOT filter by similarity — every rule in the
    collection is returned so the model can check the diff against the complete
    rule set. This guarantees no violation is missed due to a relevance cutoff.

    Args:
        category: Which standards collection to load.
                  Must be one of: 'coding_standards', 'architecture', 'security'.

    Returns:
        All rules sorted by their position in the standards file (rule_index order).

    Raises:
        ValueError: If category is not one of the three valid values.
    """
    if category not in VALID_CATEGORIES:
        raise ValueError(
            f"Unknown category '{category}'. "
            f"Must be one of: {', '.join(sorted(VALID_CATEGORIES))}"
        )
    return list(_get_all_rules_cached(category))


def clear_rules_cache() -> None:
    """Invalidate the get_all_rules cache after the standards index is rebuilt.

    Called by ensure_index_is_fresh() so long-running processes (webhook server)
    pick up new rules on the next review without requiring a restart.
    """
    _get_all_rules_cached.cache_clear()


