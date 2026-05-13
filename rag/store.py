"""ChromaDB vector store: build the index from standards docs and expose collections."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import sys
from pathlib import Path

import threading

import chromadb
from chromadb import Collection

from rag.embedder import embed
from rag.loader import STANDARDS_FILES, load_standards

logger = logging.getLogger(__name__)

# Default location for the persistent ChromaDB database.
# Override via CHROMA_DB_PATH in .env if you want a different path.
_DEFAULT_DB_PATH = ".chroma_db"

# One client per process — ChromaDB's Rust bindings crash when multiple threads
# call PersistentClient() simultaneously (LangGraph runs agent nodes in a thread pool).
_chroma_client: chromadb.PersistentClient | None = None
_chroma_lock = threading.Lock()


def _get_client() -> chromadb.PersistentClient:
    """Return the shared ChromaDB client, creating it once and reusing across threads."""
    global _chroma_client
    with _chroma_lock:
        if _chroma_client is None:
            db_path = os.getenv("CHROMA_DB_PATH", _DEFAULT_DB_PATH)
            _chroma_client = chromadb.PersistentClient(path=str(db_path))
    return _chroma_client


def _index_collection(client, collection_name: str, chunks: list) -> None:
    """Delete and recreate a single ChromaDB collection from the given chunks."""
    try:
        client.delete_collection(collection_name)
    except Exception:
        pass  # collection didn't exist yet, that's fine

    collection = client.create_collection(
        name=collection_name,
        # cosine distance suits semantic similarity of short rule texts
        metadata={"hnsw:space": "cosine"},
    )

    texts = [c.text for c in chunks]
    embeddings = embed(texts)

    collection.add(
        ids=[c.doc_id for c in chunks],
        embeddings=embeddings,
        documents=texts,
        metadatas=[
            {"source": c.source, "section": c.section, "severity": c.severity, "rule_index": c.rule_index}
            for c in chunks
        ],
    )
    logger.info("Indexed %d chunks -> collection '%s'", len(chunks), collection_name)


def _rebuild_collections(standards_dir_str: str, collection_names: list[str]) -> None:
    """Index specific collections from a standards directory.

    Designed to be called as a subprocess entry point by _run_indexing_subprocess,
    so it runs in a fresh Python process with no pre-loaded LangGraph/typer/rich
    overhead — keeping peak virtual memory low on Windows.
    """
    client = _get_client()
    all_chunks = load_standards(Path(standards_dir_str))
    for name in collection_names:
        _index_collection(client, name, all_chunks[name])


def _run_indexing_subprocess(standards_dir: Path, changed: list[str]) -> None:
    """Rebuild changed collections in a subprocess to avoid Windows paging file exhaustion.

    The sentence-transformer model + PyTorch need ~350 MB of virtual address space.
    Spawning a fresh child process isolates that cost entirely; when the child exits
    its memory is released before the main review workload even starts.

    Arguments are passed via environment variables to avoid shell-quoting issues
    with Windows paths containing spaces, backslashes, or non-ASCII characters.
    """
    import subprocess
    import sys

    collection_names = [STANDARDS_FILES[f] for f in changed]
    project_root = str(Path(__file__).parent.parent)
    indexer_script = str(Path(__file__).parent / "_subprocess_indexer.py")

    env = {
        **os.environ,
        # Ensure the subprocess can find all project packages regardless of how
        # the parent process was launched (editable install, direct python call, etc.)
        "PYTHONPATH": project_root + os.pathsep + os.environ.get("PYTHONPATH", ""),
        "_INDEX_STANDARDS_DIR": str(standards_dir),
        "_INDEX_COLLECTIONS": json.dumps(collection_names),
    }

    result = subprocess.run(
        [sys.executable, indexer_script],
        env=env,
        capture_output=True,
        text=True,
    )

    # Route subprocess stdout through the parent's logger so output appears in
    # the same log stream (instead of printing directly to stdout).
    if result.stdout:
        for line in result.stdout.splitlines():
            logger.info(line)

    if result.returncode != 0:
        logger.error("Indexing subprocess stderr: %s", result.stderr[:500])
        raise RuntimeError(
            f"Standards re-indexing failed (subprocess exit code {result.returncode}). "
            f"Run: python -c \"from rag.store import build_index; build_index()\" to rebuild manually."
        )


def build_index(standards_dir: str | Path | None = None) -> None:
    """Index all standards documents into ChromaDB.

    Creates (or recreates) one collection per standards type:
      - coding_standards
      - architecture
      - security

    Run this once after cloning, and again whenever you update the standards docs.

    Args:
        standards_dir: Directory containing the .md files.
                       Defaults to the 'standards/' folder next to this package.
    """
    if standards_dir is None:
        standards_dir = Path(__file__).parent.parent / "standards"

    standards_dir = Path(standards_dir)
    client = _get_client()
    all_chunks = load_standards(standards_dir)

    for collection_name, chunks in all_chunks.items():
        _index_collection(client, collection_name, chunks)


def _compute_per_file_hashes(standards_dir: Path) -> dict[str, str]:
    """Return a SHA-256 digest for each standards file individually.

    Keys are filename stems (e.g. 'coding-standards'); values are hex digests.
    This allows ensure_index_is_fresh to re-index only the collection whose
    source file actually changed, leaving the other two untouched.
    """
    result: dict[str, str] = {}
    for filename in STANDARDS_FILES:
        filepath = standards_dir / f"{filename}.md"
        if filepath.exists():
            result[filename] = hashlib.sha256(filepath.read_bytes()).hexdigest()
    return result


def _hashes_file_path() -> Path:
    """Return the path of the JSON file where per-file hashes are stored."""
    return Path(os.getenv("CHROMA_DB_PATH", _DEFAULT_DB_PATH)) / ".standards_hashes"


def _get_stored_hashes() -> dict[str, str]:
    """Read the per-file hashes written at last index time. Returns {} if never indexed."""
    p = _hashes_file_path()
    if not p.exists():
        return {}
    return json.loads(p.read_text())


def _store_hashes(hashes: dict[str, str]) -> None:
    """Persist the per-file hashes alongside the ChromaDB data."""
    p = _hashes_file_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(hashes))


def ensure_index_is_fresh(standards_dir: str | Path | None = None) -> None:
    """Re-index only the collections whose source file has changed since last run.

    Compares a per-file SHA-256 hash against stored values. Only files whose
    hash differs are re-indexed — the other collections are left untouched.

    Designed to be called on every review (CLI or webhook) so the index is always
    current with zero manual intervention. The hash check itself is just a file
    read, so the cost when nothing changed is negligible.

    Args:
        standards_dir: Path to the standards/ directory.
                       Defaults to the project-root standards/ folder.
    """
    if standards_dir is None:
        standards_dir = Path(__file__).parent.parent / "standards"
    standards_dir = Path(standards_dir)

    current = _compute_per_file_hashes(standards_dir)
    stored = _get_stored_hashes()

    changed = [filename for filename, digest in current.items() if stored.get(filename) != digest]

    if not changed:
        logger.info("Standards index is up to date.")
        return

    if not stored:
        logger.info("No index found — building for the first time...")
    else:
        changed_names = [STANDARDS_FILES[f] for f in changed]
        logger.info("Standards changed (%s) — rebuilding...", ", ".join(changed_names))

    if sys.platform == "win32":
        # Subprocess isolates the sentence-transformer + PyTorch memory cost (~350 MB)
        # so it's released before the main review workload starts, avoiding paging file exhaustion.
        _run_indexing_subprocess(standards_dir, changed)
    else:
        collection_names = [STANDARDS_FILES[f] for f in changed]
        _rebuild_collections(str(standards_dir), collection_names)

    # Merge: carry forward unchanged hashes, overwrite only the ones that changed.
    _store_hashes({**stored, **{f: current[f] for f in changed}})

    # Invalidate the get_all_rules cache so the next review reads the rebuilt collections.
    # Required for long-running processes (webhook server) where the cache outlives a single run.
    from rag.retriever import clear_rules_cache
    clear_rules_cache()

    logger.info("Index ready.")


def get_collection(collection_name: str) -> Collection:
    """Return an existing ChromaDB collection by name.

    Args:
        collection_name: One of 'coding_standards', 'architecture', 'security'.

    Raises:
        ValueError: If the collection hasn't been built yet (run build_index first).
    """
    client = _get_client()
    try:
        return client.get_collection(collection_name)
    except Exception:
        raise ValueError(
            f"Collection '{collection_name}' not found in ChromaDB.\n"
            f"Run: python -c \"from rag.store import build_index; build_index()\""
        )
