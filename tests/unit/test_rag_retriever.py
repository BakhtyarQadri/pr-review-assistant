"""Unit tests for rag/retriever.py — mocks ChromaDB and embedder."""

from __future__ import annotations

import pytest

from rag.retriever import VALID_CATEGORIES, retrieve, get_all_rules, clear_rules_cache


def _make_query_result(
    docs: list[str],
    sections: list[str],
    distances: list[float],
    severities: list[str] | None = None,
) -> dict:
    """Helper: build the dict shape that chromadb.Collection.query() returns."""
    if severities is None:
        severities = ["WARNING"] * len(docs)
    return {
        "documents": [docs],
        "metadatas": [[
            {"source": "coding_standards", "section": s, "severity": sev}
            for s, sev in zip(sections, severities)
        ]],
        "distances": [distances],
    }


# ── retrieve — happy path ──────────────────────────────────────────────────────

def test_retrieve_returns_retrieved_rule_objects(mocker):
    """retrieve() must return RetrievedRule dataclasses, not raw dicts."""
    mock_collection = mocker.MagicMock()
    mock_collection.count.return_value = 5
    mock_collection.query.return_value = _make_query_result(
        docs=["No System.out.println — use SLF4J"],
        sections=["Code Style"],
        distances=[0.12],
    )
    mocker.patch("rag.retriever.get_collection", return_value=mock_collection)
    mocker.patch("rag.retriever.embed_single", return_value=[0.1] * 384)

    rules = retrieve("System.out.println('hello')", "coding_standards")

    assert len(rules) == 1
    assert rules[0].section == "Code Style"
    assert rules[0].severity == "WARNING"
    assert rules[0].score == pytest.approx(0.12)


def test_retrieve_passes_correct_collection_name(mocker):
    """retrieve() must query the collection matching the requested category."""
    mock_get = mocker.patch("rag.retriever.get_collection")
    mock_collection = mocker.MagicMock()
    mock_collection.count.return_value = 1
    mock_collection.query.return_value = _make_query_result(["rule"], ["S"], [0.1])
    mock_get.return_value = mock_collection
    mocker.patch("rag.retriever.embed_single", return_value=[0.0] * 384)

    retrieve("some code", "architecture")

    mock_get.assert_called_once_with("architecture")


def test_retrieve_respects_top_k(mocker):
    """n_results passed to chromadb must equal top_k (or collection size if smaller)."""
    mock_collection = mocker.MagicMock()
    mock_collection.count.return_value = 10
    mock_collection.query.return_value = _make_query_result(
        ["r1", "r2"], ["S1", "S2"], [0.1, 0.2]
    )
    mocker.patch("rag.retriever.get_collection", return_value=mock_collection)
    mocker.patch("rag.retriever.embed_single", return_value=[0.0] * 384)

    retrieve("code", "security", top_k=2)

    call_kwargs = mock_collection.query.call_args.kwargs
    assert call_kwargs["n_results"] == 2


def test_retrieve_caps_top_k_at_collection_size(mocker):
    """If the collection has fewer docs than top_k, n_results must not exceed count."""
    mock_collection = mocker.MagicMock()
    mock_collection.count.return_value = 1  # only 1 doc in collection
    mock_collection.query.return_value = _make_query_result(["r1"], ["S1"], [0.05])
    mocker.patch("rag.retriever.get_collection", return_value=mock_collection)
    mocker.patch("rag.retriever.embed_single", return_value=[0.0] * 384)

    retrieve("code", "coding_standards", top_k=10)

    call_kwargs = mock_collection.query.call_args.kwargs
    assert call_kwargs["n_results"] == 1


# ── retrieve — validation ──────────────────────────────────────────────────────

def test_retrieve_raises_for_unknown_category():
    """An invalid category name must raise ValueError with a helpful message."""
    with pytest.raises(ValueError, match="Unknown category"):
        retrieve("some code", "not_a_real_category")


@pytest.mark.parametrize("category", sorted(VALID_CATEGORIES))
def test_retrieve_accepts_all_valid_categories(mocker, category):
    """All three valid category names must be accepted without raising."""
    mock_collection = mocker.MagicMock()
    mock_collection.count.return_value = 1
    mock_collection.query.return_value = _make_query_result(["rule"], ["Section"], [0.1])
    mocker.patch("rag.retriever.get_collection", return_value=mock_collection)
    mocker.patch("rag.retriever.embed_single", return_value=[0.0] * 384)

    # Should not raise
    rules = retrieve("some code", category)
    assert isinstance(rules, list)


# ── get_all_rules ──────────────────────────────────────────────────────────────

def _make_get_result(docs: list[str], sections: list[str], severities: list[str], rule_indices: list[int]) -> dict:
    """Helper: build the dict shape that chromadb.Collection.get() returns."""
    return {
        "documents": docs,
        "metadatas": [
            {"source": "coding_standards", "section": s, "severity": sev, "rule_index": idx}
            for s, sev, idx in zip(sections, severities, rule_indices)
        ],
    }


def test_get_all_rules_returns_all_documents(mocker):
    """get_all_rules must return a RetrievedRule for every document in the collection."""
    mock_collection = mocker.MagicMock()
    mock_collection.get.return_value = _make_get_result(
        docs=["Rule A", "Rule B", "Rule C"],
        sections=["S1", "S2", "S3"],
        severities=["CRITICAL", "WARNING", "SUGGESTION"],
        rule_indices=[0, 1, 2],
    )
    mocker.patch("rag.retriever.get_collection", return_value=mock_collection)

    rules = get_all_rules("coding_standards")

    assert len(rules) == 3


def test_get_all_rules_preserves_standards_file_order(mocker):
    """Rules must be sorted by rule_index regardless of storage order."""
    mock_collection = mocker.MagicMock()
    # Simulate ChromaDB returning documents in non-sequential order
    mock_collection.get.return_value = _make_get_result(
        docs=["Rule C", "Rule A", "Rule B"],
        sections=["S3", "S1", "S2"],
        severities=["SUGGESTION", "CRITICAL", "WARNING"],
        rule_indices=[2, 0, 1],
    )
    mocker.patch("rag.retriever.get_collection", return_value=mock_collection)

    rules = get_all_rules("coding_standards")

    # Must be sorted by rule_index: Rule A (0), Rule B (1), Rule C (2)
    assert rules[0].text == "Rule A"
    assert rules[1].text == "Rule B"
    assert rules[2].text == "Rule C"


def test_get_all_rules_reads_severity_from_metadata(mocker):
    """Severity must come from ChromaDB metadata, not default to WARNING."""
    mock_collection = mocker.MagicMock()
    mock_collection.get.return_value = _make_get_result(
        docs=["Critical rule"],
        sections=["Security"],
        severities=["CRITICAL"],
        rule_indices=[0],
    )
    mocker.patch("rag.retriever.get_collection", return_value=mock_collection)

    rules = get_all_rules("security")

    assert rules[0].severity == "CRITICAL"
    assert rules[0].score == 0.0  # no similarity score for full-scan


def test_get_all_rules_raises_for_unknown_category():
    """An invalid category must raise ValueError."""
    with pytest.raises(ValueError, match="Unknown category"):
        get_all_rules("not_a_real_category")


@pytest.mark.parametrize("category", sorted(VALID_CATEGORIES))
def test_get_all_rules_accepts_all_valid_categories(mocker, category):
    """All three valid category names must be accepted without raising."""
    mock_collection = mocker.MagicMock()
    mock_collection.get.return_value = _make_get_result(["rule"], ["S"], ["WARNING"], [0])
    mocker.patch("rag.retriever.get_collection", return_value=mock_collection)

    rules = get_all_rules(category)
    assert isinstance(rules, list)


# ── get_all_rules — cache behaviour ───────────────────────────────────────────

def test_get_all_rules_cache_hit_does_not_requery_chromadb(mocker):
    """A second call with the same category must return the cached result without re-querying ChromaDB."""
    clear_rules_cache()  # ensure a clean slate — lru_cache is module-level state

    mock_collection = mocker.MagicMock()
    mock_collection.get.return_value = _make_get_result(["Rule A"], ["S"], ["WARNING"], [0])
    mocker.patch("rag.retriever.get_collection", return_value=mock_collection)

    get_all_rules("coding_standards")
    get_all_rules("coding_standards")  # second call — must be a cache hit

    # ChromaDB was only queried once despite two get_all_rules calls
    assert mock_collection.get.call_count == 1

    clear_rules_cache()  # clean up so this test does not pollute others


def test_get_all_rules_cache_clear_forces_fresh_chromadb_query(mocker):
    """After cache_clear(), the next call must re-query ChromaDB instead of using the stale cache."""
    clear_rules_cache()

    mock_collection = mocker.MagicMock()
    mock_collection.get.return_value = _make_get_result(["Rule A"], ["S"], ["WARNING"], [0])
    mocker.patch("rag.retriever.get_collection", return_value=mock_collection)

    get_all_rules("architecture")
    clear_rules_cache()   # simulates what ensure_index_is_fresh() does after a re-index
    get_all_rules("architecture")  # must re-query — cache was cleared

    assert mock_collection.get.call_count == 2

    clear_rules_cache()  # clean up
