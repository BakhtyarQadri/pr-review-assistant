"""Shared pytest fixtures and configuration."""

from __future__ import annotations

import os

import pytest


@pytest.fixture(autouse=True)
def set_test_env(monkeypatch):
    """Set dummy environment variables for all tests so imports don't fail.

    Real API calls are always mocked in tests — these values are never sent
    to any external service.
    """
    monkeypatch.setenv("GOOGLE_API_KEY", "AIzaSy-test-key")
    monkeypatch.setenv("GITHUB_TOKEN", "ghp_test_token")
    monkeypatch.setenv("GITHUB_WEBHOOK_SECRET", "test-secret")
    monkeypatch.setenv("CHROMA_DB_PATH", ".test_chroma_db")
    monkeypatch.setenv("LLM_MODEL", "gemini-2.0-flash")
