"""Wrapper around sentence-transformers for generating text embeddings."""

from __future__ import annotations

import threading
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

# Using all-MiniLM-L6-v2: fast, ~80 MB, good semantic similarity.
# No API key needed — runs entirely locally.
MODEL_NAME = "all-MiniLM-L6-v2"

# Thread-safe singleton — lru_cache alone doesn't prevent multiple threads from
# loading the model simultaneously before the first call populates the cache.
_model: "SentenceTransformer | None" = None
_model_lock = threading.Lock()


def _get_model() -> "SentenceTransformer":
    """Load the embedding model once and reuse it across threads."""
    global _model
    with _model_lock:
        if _model is None:
            from sentence_transformers import SentenceTransformer  # deferred import
            _model = SentenceTransformer(MODEL_NAME)
    return _model


def embed(texts: list[str]) -> list[list[float]]:
    """Convert a list of strings into embedding vectors.

    Args:
        texts: Strings to embed. Can be rule chunks or code diff snippets.

    Returns:
        List of float vectors, one per input string.
        Each vector has 384 dimensions (all-MiniLM-L6-v2 output size).
    """
    if not texts:
        return []

    model = _get_model()
    # encode() returns a numpy array; tolist() converts to plain Python floats
    # which ChromaDB and JSON serialization both expect.
    vectors = model.encode(texts, show_progress_bar=False)
    return vectors.tolist()


def embed_single(text: str) -> list[float]:
    """Convenience wrapper to embed one string and return a single vector."""
    return embed([text])[0]
