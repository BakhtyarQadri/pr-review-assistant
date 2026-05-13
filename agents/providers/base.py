"""Abstract LLM provider interface — one implementation per vendor."""

from __future__ import annotations

import os
from abc import ABC, abstractmethod


def _get_concurrency() -> int:
    """Read LLM_CONCURRENCY from env. Default 1 is safe for free-tier (15 RPM) quotas.
    Set to 2 or 3 on paid plans to cut wall-clock review time proportionally.
    """
    try:
        return max(1, int(os.getenv("LLM_CONCURRENCY", "1")))
    except ValueError:
        return 1


class LLMProvider(ABC):
    @abstractmethod
    def call_review(self, system_prompt: str, user_message: str) -> list[dict]:
        """Forced-function-call review. Returns raw findings as a list of dicts."""

    @abstractmethod
    def call_text(self, prompt: str, max_tokens: int = 300) -> str:
        """Free-text generation. Returns response string."""
