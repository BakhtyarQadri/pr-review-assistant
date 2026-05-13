"""Google Gemini implementation of LLMProvider."""

from __future__ import annotations

import logging
import os
import re
import time
import threading

from google import genai
from google.genai import types
from google.genai.errors import ClientError, ServerError

from agents.providers.base import LLMProvider, _get_concurrency

logger = logging.getLogger(__name__)

# Built once at import time — same schema for every call, no need to rebuild per request.
_FINDINGS_TOOL = types.Tool(
    function_declarations=[
        types.FunctionDeclaration(
            name="report_findings",
            description=(
                "Report ALL code review findings found in the file diff. "
                "Return an empty findings list if the code is clean."
            ),
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "findings": types.Schema(
                        type=types.Type.ARRAY,
                        description="List of review findings. Empty list means no issues found.",
                        items=types.Schema(
                            type=types.Type.OBJECT,
                            properties={
                                "line_start": types.Schema(
                                    type=types.Type.INTEGER,
                                    description="First line of the problematic code (1-based). Omit if unknown.",
                                ),
                                "line_end": types.Schema(
                                    type=types.Type.INTEGER,
                                    description="Last line of the problematic code (inclusive). Omit if unknown.",
                                ),
                                "severity": types.Schema(
                                    type=types.Type.STRING,
                                    enum=["CRITICAL", "WARNING", "SUGGESTION"],
                                    description="How serious this finding is.",
                                ),
                                "rule_violated": types.Schema(
                                    type=types.Type.STRING,
                                    description=(
                                        "Copy the EXACT text of the violated rule VERBATIM from the "
                                        "Relevant Standards Rules section above. Do NOT paraphrase, "
                                        "summarize, or rephrase. If multiple rules are violated, "
                                        "report a separate finding for each one."
                                    ),
                                ),
                                "issue": types.Schema(
                                    type=types.Type.STRING,
                                    description="Clear explanation of what is wrong and why it matters.",
                                ),
                                "suggested_fix": types.Schema(
                                    type=types.Type.STRING,
                                    description="Concrete fix — preferably a code snippet.",
                                ),
                            },
                            required=["severity", "rule_violated", "issue", "suggested_fix"],
                        ),
                    )
                },
                required=["findings"],
            ),
        )
    ]
)


class GeminiProvider(LLMProvider):
    """Calls the Google Gemini API for structured review and free-text generation."""

    def __init__(self) -> None:
        self._client: genai.Client | None = None
        self._model: str = os.getenv("LLM_MODEL", "gemini-2.0-flash-lite")
        self._client_lock = threading.Lock()
        self._semaphore = threading.Semaphore(_get_concurrency())
        # Set GEMINI_THINKING_MODEL=true in .env when using a thinking model (e.g. gemini-2.5-pro).
        # Thinking models require thinking_budget=0 for forced function calling; non-thinking
        # models crash if ThinkingConfig is passed, so this must be explicit rather than guessed.
        self._is_thinking: bool = os.getenv("GEMINI_THINKING_MODEL", "false").lower() in ("1", "true", "yes")

    # ── internal helpers ───────────────────────────────────────────────────────

    def _get_client(self) -> genai.Client:
        """Return a shared Gemini client, creating it on first call (thread-safe)."""
        with self._client_lock:
            if self._client is None:
                api_key = os.getenv("GOOGLE_API_KEY")
                if not api_key:
                    raise EnvironmentError(
                        "GOOGLE_API_KEY is not set.\n"
                        "Copy .env.example to .env and add your Google Gemini API key."
                    )
                self._client = genai.Client(api_key=api_key)
        return self._client

    def _get_model(self) -> str:
        """Return the configured Gemini model name."""
        return self._model

    def _build_review_config(self, model: str, system_prompt: str) -> types.GenerateContentConfig:
        """Build GenerateContentConfig for forced function-call review."""
        kwargs: dict = dict(
            system_instruction=system_prompt,
            tools=[_FINDINGS_TOOL],
            tool_config=types.ToolConfig(
                function_calling_config=types.FunctionCallingConfig(
                    mode=types.FunctionCallingConfigMode.ANY,
                    allowed_function_names=["report_findings"],
                )
            ),
            max_output_tokens=4096,
            temperature=0.0,
        )
        if self._is_thinking:
            kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=0)
        return types.GenerateContentConfig(**kwargs)

    def _build_text_config(self, model: str, max_tokens: int) -> types.GenerateContentConfig:
        """Build GenerateContentConfig for free-text generation."""
        kwargs: dict = dict(
            max_output_tokens=max_tokens,
            temperature=0.0,
        )
        if self._is_thinking:
            kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=0)
        return types.GenerateContentConfig(**kwargs)

    # ── LLMProvider interface ──────────────────────────────────────────────────

    def call_review(self, system_prompt: str, user_message: str) -> list[dict]:
        """Force a report_findings tool call and return raw findings dicts."""
        client = self._get_client()
        model = self._get_model()
        config = self._build_review_config(model, system_prompt)
        with self._semaphore:
            response = self._call_with_retry(client, model, user_message, config)
        findings: list[dict] = []
        for fn in (response.function_calls or []):
            if fn.name == "report_findings":
                findings.extend(fn.args.get("findings", []))
        return findings

    def call_text(self, prompt: str, max_tokens: int = 300) -> str:
        """Generate free text and return the response string."""
        client = self._get_client()
        model = self._get_model()
        config = self._build_text_config(model, max_tokens)
        with self._semaphore:
            response = self._call_with_retry(client, model, prompt, config)
        parts = response.candidates[0].content.parts if response.candidates else []
        return " ".join(p.text for p in parts if p.text).strip() or "Review completed."

    def _call_with_retry(self, client, model: str, contents: str, config, max_retries: int = 3):
        """Retry on transient errors (5xx and 429 rate limits) with a fixed 10s wait.

        429 has two causes: per-minute rate limit (retryable) and daily quota exhaustion (fatal).
        We retry up to max_retries times; if 429 persists on the final attempt,
        it is likely a daily quota exhaustion and we raise a clear error.
        """
        for attempt in range(max_retries):
            try:
                return client.models.generate_content(model=model, contents=contents, config=config)
            except ClientError as e:
                if e.code == 429:
                    if attempt == max_retries - 1:
                        raise RuntimeError(
                            f"Gemini API quota exceeded for model '{model}'.\n"
                            f"Options:\n"
                            f"  1. Wait until tomorrow for the quota to reset.\n"
                            f"  2. Switch to a different model by setting LLM_MODEL in your .env file.\n"
                            f"     See available models at: https://ai.google.dev/gemini-api/docs/models"
                        ) from e
                    wait = 5 * (attempt + 1)
                    logger.warning(
                        "Gemini rate limit (429) on attempt %d/%d, retrying in %ds...",
                        attempt + 1, max_retries, wait,
                    )
                    time.sleep(wait)
                else:
                    raise
            except ServerError as e:
                if attempt == max_retries - 1:
                    raise
                match = re.search(r"retry in (\d+\.?\d*)\s*s", str(e))
                wait = float(match.group(1)) + 2 if match else 5 * (attempt + 1)
                logger.warning("Gemini server error %s on attempt %d/%d, retrying in %.0fs...", e.code, attempt + 1, max_retries, wait)
                time.sleep(wait)
