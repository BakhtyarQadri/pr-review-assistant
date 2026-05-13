"""Entry point for the RAG indexing subprocess spawned by rag.store.

Arguments are passed via environment variables to avoid shell-quoting issues
with Windows paths that contain spaces or backslashes.

Expected env vars:
    _INDEX_STANDARDS_DIR  — absolute path to the standards/ directory
    _INDEX_COLLECTIONS    — JSON array of ChromaDB collection names to rebuild
"""

from __future__ import annotations

import json
import os

if __name__ == "__main__":
    standards_dir = os.environ["_INDEX_STANDARDS_DIR"]
    collection_names = json.loads(os.environ["_INDEX_COLLECTIONS"])
    from rag.store import _rebuild_collections
    _rebuild_collections(standards_dir, collection_names)
