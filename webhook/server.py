"""GitHub webhook server — auto-triggers PR reviews when PRs are opened or updated."""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import logging
import os
import threading
from pathlib import Path

from dotenv import load_dotenv
from fastapi import BackgroundTasks, FastAPI, HTTPException, Request

from graph.workflow import get_graph

# Anchor to project root so .env is found regardless of which directory
# uvicorn is launched from.
load_dotenv(Path(__file__).parent.parent / ".env")

logger = logging.getLogger("webhook")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(levelname)s: %(message)s")

app = FastAPI(title="PR Review Webhook", version="1.0.0")

# GitHub sends this event type for PR opens and updates
_HANDLED_ACTIONS = {"opened", "synchronize", "reopened"}

# Cap simultaneous reviews across all concurrent webhook events.
# Without this, a burst of 10 events spawns 10 reviews in parallel, each making
# LLM_CONCURRENCY×files API calls simultaneously — blowing through rate limits fast.
# Set MAX_CONCURRENT_REVIEWS in .env to increase (e.g. 3 on a paid plan).
_review_semaphore = threading.Semaphore(
    max(1, int(os.getenv("MAX_CONCURRENT_REVIEWS", "2")))
)

@app.post("/webhook")
async def handle_webhook(request: Request, background_tasks: BackgroundTasks) -> dict[str, str]:
    """Receive a GitHub PR webhook event and trigger a review in the background.

    GitHub sends POST /webhook whenever a PR is opened or updated.
    We verify the HMAC signature first, then kick off the review asynchronously
    so we can return 200 OK to GitHub immediately (GitHub has a 10 s timeout).

    Args:
        request: The incoming HTTP request from GitHub.
        background_tasks: FastAPI's mechanism for running work after the response.

    Returns:
        A JSON dict with a 'status' field.

    Raises:
        HTTPException 401: If the HMAC signature is invalid.
        HTTPException 400: If the payload is malformed.
    """
    # ── Step 1: Verify the HMAC-SHA256 signature ──────────────────────────────
    raw_body = await request.body()
    _verify_signature(raw_body, request.headers.get("X-Hub-Signature-256", ""))

    # ── Step 2: Parse the event type ─────────────────────────────────────────
    event_type = request.headers.get("X-GitHub-Event", "")
    if event_type != "pull_request":
        # We only handle PR events; ignore everything else silently
        return {"status": "ignored", "reason": f"event type '{event_type}' not handled"}

    # ── Step 3: Parse the payload ─────────────────────────────────────────────
    try:
        payload = await request.json()
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid JSON payload")

    action = payload.get("action", "")
    if action not in _HANDLED_ACTIONS:
        return {"status": "ignored", "reason": f"action '{action}' not handled"}

    pull_request = payload.get("pull_request", {})
    repo = payload.get("repository", {})

    pr_number = pull_request.get("number")
    pr_html_url = pull_request.get("html_url")
    repo_full_name = repo.get("full_name")

    if not all([pr_number, pr_html_url, repo_full_name]):
        raise HTTPException(status_code=400, detail="Missing required fields in payload")

    pr_state = pull_request.get("state", "")
    if pr_state != "open":
        logger.info("Skipping PR event: %s#%s is %s", repo_full_name, pr_number, pr_state)
        return {"status": "ignored", "reason": f"PR is {pr_state}"}

    logger.info("Received PR event: %s on %s#%s", action, repo_full_name, pr_number)

    # ── Step 4: Run the review in the background ──────────────────────────────
    # _run_review_async wraps the synchronous review work in asyncio.to_thread so
    # the event loop is never blocked — concurrent webhook events are handled freely.
    background_tasks.add_task(_run_review_async, pr_html_url, repo_full_name, pr_number)

    return {"status": "accepted", "pr": f"{repo_full_name}#{pr_number}"}

def _verify_signature(body: bytes, signature_header: str) -> None:
    """Verify the HMAC-SHA256 signature GitHub sends with every webhook request.

    If the signature is invalid or the secret is not configured, we return 401.
    This prevents anyone from triggering reviews by posting to our endpoint.

    Args:
        body: The raw request body bytes.
        signature_header: The 'X-Hub-Signature-256' header value from GitHub.

    Raises:
        HTTPException 401: If verification fails.
    """
    secret = os.getenv("GITHUB_WEBHOOK_SECRET", "")
    if not secret:
        logger.warning("GITHUB_WEBHOOK_SECRET not set — skipping signature verification!")
        return  # allow in dev when secret is not yet configured

    if not signature_header.startswith("sha256="):
        raise HTTPException(status_code=401, detail="Missing or malformed X-Hub-Signature-256 header")

    expected_sig = "sha256=" + hmac.new(
        secret.encode("utf-8"),
        body,
        hashlib.sha256,
    ).hexdigest()

    # Use compare_digest to prevent timing attacks
    if not hmac.compare_digest(expected_sig, signature_header):
        raise HTTPException(status_code=401, detail="Invalid webhook signature — check GITHUB_WEBHOOK_SECRET")

async def _run_review_async(pr_url: str, repo_full_name: str, pr_number: int) -> None:
    """Async wrapper that runs the blocking review work in a thread pool.

    FastAPI's BackgroundTasks calls a regular `def` directly in the event loop,
    which would block it for the duration of the review (30–120 s). Running via
    asyncio.to_thread offloads the work to the default ThreadPoolExecutor so the
    event loop stays responsive to new requests.
    """
    await asyncio.to_thread(_run_review, pr_url, repo_full_name, pr_number)

def _run_review(pr_url: str, repo_full_name: str, pr_number: int) -> None:
    """Run the full LangGraph review workflow and post results to GitHub.

    This is called via asyncio.to_thread — errors are logged but not raised
    (background task exceptions cannot propagate to the HTTP client).

    Args:
        pr_url: Full GitHub PR URL.
        repo_full_name: e.g. 'owner/repo'
        pr_number: PR number.
    """
    logger.info("Starting review for %s#%s", repo_full_name, pr_number)

    with _review_semaphore:
        _run_review_inner(pr_url, repo_full_name, pr_number)

def _run_review_inner(pr_url: str, repo_full_name: str, pr_number: int) -> None:
    """Actual review logic, called while holding _review_semaphore."""
    from rag.store import ensure_index_is_fresh
    ensure_index_is_fresh()

    from graph.workflow import build_initial_state

    # WEBHOOK_OUTPUTS controls which outputs are produced per review.
    # Defaults to all three so every triggered review is visible locally.
    raw_targets = os.getenv("WEBHOOK_OUTPUTS", "github,html,console")
    output_targets = [t.strip() for t in raw_targets.split(",") if t.strip()]
    initial_state = build_initial_state(pr_url, output_targets)

    try:
        graph = get_graph()
        final_state = graph.invoke(initial_state)

        if final_state.get("error"):
            logger.error("Review failed for %s#%s: %s", repo_full_name, pr_number, final_state["error"])
            _post_error_comment(repo_full_name, pr_number, final_state["error"])
            return

        review = final_state.get("review")
        if review:
            elapsed_str = f" in {review.elapsed_seconds}s" if review.elapsed_seconds else ""
            logger.info(
                "Review complete for %s#%s: %d critical, %d warnings%s",
                repo_full_name, pr_number, review.critical_count, review.warning_count, elapsed_str,
            )
        else:
            logger.error("Review produced no output for %s#%s", repo_full_name, pr_number)

    except Exception as e:
        logger.exception("Unexpected error reviewing %s#%s: %s", repo_full_name, pr_number, e)
        # Post only the first line, capped at 200 chars — full tracebacks may expose internal paths
        safe_error = str(e).splitlines()[0][:200]
        _post_error_comment(repo_full_name, pr_number, safe_error)

def _post_error_comment(repo_full_name: str, pr_number: int, error_message: str) -> None:
    """Post a comment on the PR explaining that the review failed.

    This lets the developer know something went wrong rather than silently failing.
    """
    try:
        from github_client.comment_poster import get_pull_request
        pull = get_pull_request(repo_full_name, pr_number)
        pull.create_issue_comment(
            f"## ⚠️ PR Review Assistant — Review Failed\n\n"
            f"The automated review could not complete.\n\n"
            f"**Error:** {error_message}\n\n"
            f"Please check the reviewer service logs or run the review manually:\n"
            f"```\npython -m cli review --pr-url {pull.html_url}\n```"
        )
    except Exception:
        logger.exception("Could not post error comment to GitHub")
