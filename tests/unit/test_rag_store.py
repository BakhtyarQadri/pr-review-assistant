"""Unit tests for rag/store.py — per-file hash-based freshness check."""

from __future__ import annotations

from pathlib import Path

import pytest

from rag.loader import STANDARDS_FILES
from rag.store import (
    _compute_per_file_hashes,
    _get_stored_hashes,
    _hashes_file_path,
    _store_hashes,
    ensure_index_is_fresh,
    _run_indexing_subprocess,
)


# ── helpers ────────────────────────────────────────────────────────────────────

def _write_dummy_standards(directory: Path) -> None:
    """Write a minimal valid standards file for each required filename."""
    for filename in STANDARDS_FILES:
        (directory / f"{filename}.md").write_text(f"## Rule\n\nContent for {filename}.")


# ── _compute_per_file_hashes ───────────────────────────────────────────────────

def test_compute_per_file_hashes_returns_one_entry_per_file(tmp_path):
    """Must return exactly one hash entry per standards file."""
    _write_dummy_standards(tmp_path)
    hashes = _compute_per_file_hashes(tmp_path)
    assert set(hashes.keys()) == set(STANDARDS_FILES.keys())


def test_compute_per_file_hashes_are_deterministic(tmp_path):
    """Same file contents must always produce the same hash for each file."""
    _write_dummy_standards(tmp_path)
    assert _compute_per_file_hashes(tmp_path) == _compute_per_file_hashes(tmp_path)


def test_compute_per_file_hashes_only_changed_file_differs(tmp_path):
    """Editing one file must change only that file's hash, not the others."""
    _write_dummy_standards(tmp_path)
    before = _compute_per_file_hashes(tmp_path)

    changed_file = sorted(STANDARDS_FILES.keys())[0]
    (tmp_path / f"{changed_file}.md").write_text("## Changed Rule\n\nDifferent content.")

    after = _compute_per_file_hashes(tmp_path)

    assert after[changed_file] != before[changed_file]
    for filename in STANDARDS_FILES:
        if filename != changed_file:
            assert after[filename] == before[filename]


def test_compute_per_file_hashes_values_are_hex_strings(tmp_path):
    """Each hash value must be a 64-character lowercase hex string (SHA-256)."""
    _write_dummy_standards(tmp_path)
    for digest in _compute_per_file_hashes(tmp_path).values():
        assert len(digest) == 64
        assert all(c in "0123456789abcdef" for c in digest)


# ── _get_stored_hashes / _store_hashes ────────────────────────────────────────

def test_get_stored_hashes_returns_empty_dict_when_no_file_exists(monkeypatch, tmp_path):
    """_get_stored_hashes must return {} if the hashes file doesn't exist yet."""
    monkeypatch.setenv("CHROMA_DB_PATH", str(tmp_path / "chroma"))
    assert _get_stored_hashes() == {}


def test_store_and_retrieve_hashes_round_trip(monkeypatch, tmp_path):
    """A dict written by _store_hashes must be readable back by _get_stored_hashes."""
    monkeypatch.setenv("CHROMA_DB_PATH", str(tmp_path / "chroma"))
    hashes = {"coding-standards": "abc123", "architectural-guidelines": "def456"}
    _store_hashes(hashes)
    assert _get_stored_hashes() == hashes


def test_store_hashes_creates_parent_directory(monkeypatch, tmp_path):
    """_store_hashes must create the ChromaDB directory if it doesn't exist yet."""
    db_path = tmp_path / "new_chroma_dir"
    monkeypatch.setenv("CHROMA_DB_PATH", str(db_path))
    assert not db_path.exists()
    _store_hashes({"coding-standards": "deadbeef"})
    assert (db_path / ".standards_hashes").exists()


# ── ensure_index_is_fresh ──────────────────────────────────────────────────────

def test_ensure_indexes_all_collections_on_first_run(mocker, monkeypatch, tmp_path):
    """When no hashes are stored, all three collections must be indexed."""
    _write_dummy_standards(tmp_path)
    monkeypatch.setenv("CHROMA_DB_PATH", str(tmp_path / "chroma"))
    mock_subprocess = mocker.patch("rag.store._run_indexing_subprocess")

    ensure_index_is_fresh(tmp_path)

    assert mock_subprocess.call_count == 1
    _, changed = mock_subprocess.call_args.args
    assert set(changed) == set(STANDARDS_FILES.keys())


def test_ensure_skips_all_when_hashes_match(mocker, monkeypatch, tmp_path):
    """When all stored hashes match, no subprocess must be spawned."""
    _write_dummy_standards(tmp_path)
    monkeypatch.setenv("CHROMA_DB_PATH", str(tmp_path / "chroma"))

    current_hashes = _compute_per_file_hashes(tmp_path)
    _store_hashes(current_hashes)

    mock_subprocess = mocker.patch("rag.store._run_indexing_subprocess")
    ensure_index_is_fresh(tmp_path)

    mock_subprocess.assert_not_called()


def test_ensure_only_reindexes_changed_file(mocker, monkeypatch, tmp_path):
    """When one file changes, only that file's stem must be passed to the subprocess."""
    _write_dummy_standards(tmp_path)
    monkeypatch.setenv("CHROMA_DB_PATH", str(tmp_path / "chroma"))

    # Store hashes for all three files as current
    _store_hashes(_compute_per_file_hashes(tmp_path))

    # Now change exactly one file
    changed_stem = "coding-standards"
    (tmp_path / f"{changed_stem}.md").write_text("## New Rule\n\n- [🔴 CRITICAL] Something changed.", encoding="utf-8")

    mock_subprocess = mocker.patch("rag.store._run_indexing_subprocess")

    ensure_index_is_fresh(tmp_path)

    assert mock_subprocess.call_count == 1
    _, changed = mock_subprocess.call_args.args
    assert changed == [changed_stem]


def test_ensure_preserves_unchanged_hashes_after_partial_rebuild(mocker, monkeypatch, tmp_path):
    """After a partial rebuild, unchanged files must keep their stored hashes."""
    _write_dummy_standards(tmp_path)
    monkeypatch.setenv("CHROMA_DB_PATH", str(tmp_path / "chroma"))

    original_hashes = _compute_per_file_hashes(tmp_path)
    _store_hashes(original_hashes)

    # Change one file
    changed_stem = "security-checklist"
    (tmp_path / f"{changed_stem}.md").write_text("## Changed\n\n- [🔴 CRITICAL] New rule.", encoding="utf-8")

    mocker.patch("rag.store._run_indexing_subprocess")

    ensure_index_is_fresh(tmp_path)

    stored = _get_stored_hashes()
    for stem, digest in original_hashes.items():
        if stem != changed_stem:
            assert stored[stem] == digest, f"Unchanged file {stem} must keep its hash"


def test_ensure_stores_updated_hash_after_rebuild(mocker, monkeypatch, tmp_path):
    """After re-indexing a changed file, its new hash must be persisted."""
    _write_dummy_standards(tmp_path)
    monkeypatch.setenv("CHROMA_DB_PATH", str(tmp_path / "chroma"))
    mocker.patch("rag.store._run_indexing_subprocess")

    ensure_index_is_fresh(tmp_path)

    expected = _compute_per_file_hashes(tmp_path)
    assert _get_stored_hashes() == expected


def test_ensure_uses_default_standards_dir_when_none_given(mocker, monkeypatch, tmp_path):
    """When standards_dir is None, the project-root standards/ folder must be used."""
    monkeypatch.setenv("CHROMA_DB_PATH", str(tmp_path / "chroma"))

    captured = {}

    def fake_compute(d):
        captured["dir"] = d
        return {}

    mocker.patch("rag.store._compute_per_file_hashes", side_effect=fake_compute)
    mocker.patch("rag.store._get_stored_hashes", return_value={})
    mocker.patch("rag.store._run_indexing_subprocess")
    mocker.patch("rag.store._store_hashes")

    ensure_index_is_fresh()  # no argument

    assert captured["dir"].name == "standards"
