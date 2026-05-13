"""Shared GitHub client singleton — single authenticated client per process."""

from __future__ import annotations

import os
import threading

from github import Github

_client: Github | None = None
_lock = threading.Lock()


def get_github_client() -> Github:
    """Return a shared authenticated GitHub client, creating it once per process.

    Thread-safe: the lock prevents two parallel threads from both initialising
    the client simultaneously (same pattern as rag/embedder.py and rag/store.py).
    """
    global _client
    with _lock:
        if _client is None:
            token = os.getenv("GITHUB_TOKEN")
            if not token:
                raise EnvironmentError(
                    "GITHUB_TOKEN is not set.\n"
                    "Create a Personal Access Token with 'repo' scope at "
                    "https://github.com/settings/tokens and add it to .env."
                )
            _client = Github(token)
    return _client
