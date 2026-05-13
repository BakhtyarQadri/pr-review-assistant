"""Anthropic implementation of LLMProvider using the anthropic SDK."""

from __future__ import annotations

import logging
import os
import threading
import time

from agents.providers.base import LLMProvider, _get_concurrency

logger = logging.getLogger(__name__)

# Anthropic tool definition — "input_schema" is the Anthropic equivalent of
# OpenAI's "parameters". Schema mirrors the Gemini provider exactly.
_FINDINGS_TOOL: dict = {
    "name": "report_findings",
    "description": (
        "Report ALL code review findings found in the file diff. "
        "Return an empty findings list if the code is clean."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "findings": {
                "type": "array",
                "description": "List of review findings. Empty list means no issues found.",
                "items": {
                    "type": "object",
                    "properties": {
                        "line_start": {
                            "type": "integer",
                            "description": "First line of the problematic code (1-based). Omit if unknown.",
                        },
                        "line_end": {
                            "type": "integer",
                            "description": "Last line of the problematic code (inclusive). Omit if unknown.",
                        },
                        "severity": {
                            "type": "string",
                            "enum": ["CRITICAL", "WARNING", "SUGGESTION"],
                            "description": "How serious this finding is.",
                        },
                        "rule_violated": {
                            "type": "string",
                            "description": (
                                "Copy the EXACT text of the violated rule VERBATIM from the "
                                "Relevant Standards Rules section above. Do NOT paraphrase, "
                                "summarize, or rephrase. If multiple rules are violated, "
                                "report a separate finding for each one."
                            ),
                        },
                        "issue": {
                            "type": "string",
                            "description": "Clear explanation of what is wrong and why it matters.",
                        },
                        "suggested_fix": {
                            "type": "string",
                            "description": "Concrete fix — preferably a code snippet.",
                        },
                    },
                    "required": ["severity", "rule_violated", "issue", "suggested_fix"],
                },
            }
        },
        "required": ["findings"],
    },
}

# Forces the model to always call report_findings — equivalent to Gemini's mode=ANY.
_TOOL_CHOICE: dict = {"type": "tool", "name": "report_findings"}


class AnthropicProvider(LLMProvider):
    """Calls the Anthropic API for structured review and free-text generation."""

    def __init__(self) -> None:
        self._client = None
        self._model: str = os.getenv("LLM_MODEL", "claude-sonnet-4-6")
        self._client_lock = threading.Lock()
        # Initialised here (not at class body) so LLM_CONCURRENCY is read after load_dotenv().
        # Since _get_provider() is lru_cached, there is exactly one instance per process,
        # making instance-level semantically identical to class-level.
        self._semaphore = threading.Semaphore(_get_concurrency())

    # ── internal helpers ───────────────────────────────────────────────────────

    def _get_client(self):
        """Return a shared Anthropic client, creating it on first call (thread-safe)."""
        with self._client_lock:
            if self._client is None:
                try:
                    import anthropic as anthropic_sdk
                except ImportError as exc:
                    raise ImportError(
                        "The 'anthropic' package is required for the Anthropic provider.\n"
                        "Install it with: pip install anthropic"
                    ) from exc
                api_key = os.getenv("ANTHROPIC_API_KEY")
                if not api_key:
                    raise EnvironmentError(
                        "ANTHROPIC_API_KEY is not set.\n"
                        "Add your Anthropic API key to .env: ANTHROPIC_API_KEY=sk-ant-..."
                    )
                self._client = anthropic_sdk.Anthropic(api_key=api_key)
        return self._client

    # ── LLMProvider interface ──────────────────────────────────────────────────

    def call_review(self, system_prompt: str, user_message: str) -> list[dict]:
        """Force a report_findings tool call and return raw findings dicts."""
        client = self._get_client()
        with self._semaphore:
            response = self._call_with_retry(
                client,
                system=system_prompt,
                messages=[{"role": "user", "content": user_message}],
                tools=[_FINDINGS_TOOL],
                tool_choice=_TOOL_CHOICE,
                max_tokens=4096,
            )
        findings: list[dict] = []
        for block in (response.content or []):
            if getattr(block, "type", None) == "tool_use" and block.name == "report_findings":
                findings.extend(block.input.get("findings", []))
        return findings

    def call_text(self, prompt: str, max_tokens: int = 300) -> str:
        """Generate free text and return the response string."""
        client = self._get_client()
        with self._semaphore:
            response = self._call_with_retry(
                client,
                system=None,
                messages=[{"role": "user", "content": prompt}],
                tools=None,
                tool_choice=None,
                max_tokens=max_tokens,
            )
        for block in (response.content or []):
            if getattr(block, "type", None) == "text":
                return block.text.strip()
        return "Review completed."

    def _call_with_retry(
        self,
        client,
        system: str | None,
        messages: list[dict],
        tools: list[dict] | None,
        tool_choice: dict | None,
        max_tokens: int,
        max_retries: int = 3,
    ):
        """Retry on rate limits (429) and API overload (529) with exponential backoff."""
        import anthropic as anthropic_sdk

        kwargs: dict = dict(
            model=self._model,
            messages=messages,
            max_tokens=max_tokens,
            temperature=0,
        )
        if system:
            kwargs["system"] = system
        if tools:
            kwargs["tools"] = tools
        if tool_choice:
            kwargs["tool_choice"] = tool_choice

        for attempt in range(max_retries):
            try:
                return client.messages.create(**kwargs)
            except anthropic_sdk.RateLimitError:
                if attempt == max_retries - 1:
                    raise RuntimeError(
                        f"Anthropic API rate limit exceeded for model '{self._model}'.\n"
                        f"Options:\n"
                        f"  1. Wait a moment and retry — per-minute limits reset quickly.\n"
                        f"  2. Lower LLM_CONCURRENCY in your .env file.\n"
                        f"  3. Check usage at: https://console.anthropic.com/settings/usage"
                    )
                wait = 5 * (attempt + 1)
                logger.warning(
                    "Anthropic rate limit (429) on attempt %d/%d, retrying in %ds...",
                    attempt + 1, max_retries, wait,
                )
                time.sleep(wait)
            except anthropic_sdk.APIStatusError as exc:
                # 529 = API overloaded; retry with backoff. Re-raise everything else.
                if exc.status_code == 529:
                    if attempt == max_retries - 1:
                        raise
                    wait = 5 * (attempt + 1)
                    logger.warning(
                        "Anthropic API overloaded (529) on attempt %d/%d, retrying in %ds...",
                        attempt + 1, max_retries, wait,
                    )
                    time.sleep(wait)
                else:
                    raise
