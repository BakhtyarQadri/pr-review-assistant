"""Integration tests for the GitHub webhook server."""

from __future__ import annotations

import hashlib
import hmac
import json

import pytest
from fastapi.testclient import TestClient


# ── Fixtures ───────────────────────────────────────────────────────────────────

TEST_SECRET = "test-webhook-secret"


@pytest.fixture()
def client(monkeypatch):
    """Return a FastAPI TestClient with GITHUB_WEBHOOK_SECRET set."""
    monkeypatch.setenv("GITHUB_WEBHOOK_SECRET", TEST_SECRET)
    from webhook.server import app
    return TestClient(app)


def _sign(body: bytes, secret: str = TEST_SECRET) -> str:
    """Compute HMAC-SHA256 signature the same way GitHub does."""
    return "sha256=" + hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()


def _pr_payload(action: str = "opened", pr_number: int = 42) -> dict:
    """Build a minimal GitHub pull_request webhook payload."""
    return {
        "action": action,
        "pull_request": {
            "number": pr_number,
            "html_url": f"https://github.com/test/repo/pull/{pr_number}",
            "title": "Test PR",
        },
        "repository": {
            "full_name": "test/repo",
        },
    }


# ── Signature verification ─────────────────────────────────────────────────────

def test_webhook_returns_401_on_missing_signature(client):
    """Requests without a valid signature header must be rejected with 401."""
    body = json.dumps(_pr_payload()).encode()
    response = client.post("/webhook", content=body, headers={"X-GitHub-Event": "pull_request"})
    assert response.status_code == 401


def test_webhook_returns_401_on_wrong_signature(client):
    """Requests signed with the wrong secret must be rejected with 401."""
    body = json.dumps(_pr_payload()).encode()
    bad_sig = _sign(body, secret="wrong-secret")
    response = client.post(
        "/webhook",
        content=body,
        headers={"X-GitHub-Event": "pull_request", "X-Hub-Signature-256": bad_sig},
    )
    assert response.status_code == 401


def test_webhook_accepts_valid_signature(client, mocker):
    """A correctly signed PR opened event must be accepted (200) and reviewed."""
    mocker.patch("webhook.server._run_review")  # don't actually call the graph

    body = json.dumps(_pr_payload("opened")).encode()
    sig = _sign(body)
    response = client.post(
        "/webhook",
        content=body,
        headers={"X-GitHub-Event": "pull_request", "X-Hub-Signature-256": sig},
    )
    assert response.status_code == 200
    assert response.json()["status"] == "accepted"


# ── Event filtering ────────────────────────────────────────────────────────────

def test_webhook_ignores_non_pr_events(client):
    """Non pull_request events must be ignored with status 'ignored'."""
    body = json.dumps({"action": "created"}).encode()
    sig = _sign(body)
    response = client.post(
        "/webhook",
        content=body,
        headers={"X-GitHub-Event": "push", "X-Hub-Signature-256": sig},
    )
    assert response.status_code == 200
    assert response.json()["status"] == "ignored"


def test_webhook_ignores_pr_closed_action(client):
    """PR closed events must be ignored (we only review open/sync)."""
    body = json.dumps(_pr_payload("closed")).encode()
    sig = _sign(body)
    response = client.post(
        "/webhook",
        content=body,
        headers={"X-GitHub-Event": "pull_request", "X-Hub-Signature-256": sig},
    )
    assert response.status_code == 200
    assert response.json()["status"] == "ignored"


@pytest.mark.parametrize("action", ["opened", "synchronize", "reopened"])
def test_webhook_handles_all_review_triggering_actions(client, mocker, action):
    """opened, synchronize, and reopened actions must all trigger a review."""
    mock_run = mocker.patch("webhook.server._run_review")

    body = json.dumps(_pr_payload(action)).encode()
    sig = _sign(body)
    response = client.post(
        "/webhook",
        content=body,
        headers={"X-GitHub-Event": "pull_request", "X-Hub-Signature-256": sig},
    )
    assert response.status_code == 200
    assert response.json()["status"] == "accepted"


# ── _run_review integration ────────────────────────────────────────────────────

def test_run_review_calls_graph_invoke(mocker):
    """_run_review must invoke the LangGraph graph with the correct pr_url."""
    mock_graph = mocker.MagicMock()
    mock_graph.invoke.return_value = {"error": None, "review": None}
    # get_graph is now a module-level import in webhook.server, so patch it there
    mocker.patch("webhook.server.get_graph", return_value=mock_graph)

    from webhook.server import _run_review
    _run_review("https://github.com/test/repo/pull/42", "test/repo", 42)

    call_args = mock_graph.invoke.call_args[0][0]
    assert call_args["pr_url"] == "https://github.com/test/repo/pull/42"
    assert "github" in call_args["output_targets"]


def test_run_review_posts_error_comment_on_workflow_error(mocker):
    """When the graph returns an error, _run_review must post an error comment."""
    mock_graph = mocker.MagicMock()
    mock_graph.invoke.return_value = {"error": "PR too large", "review": None}
    mocker.patch("webhook.server.get_graph", return_value=mock_graph)  # module-level import
    mock_error_comment = mocker.patch("webhook.server._post_error_comment")

    from webhook.server import _run_review
    _run_review("https://github.com/test/repo/pull/1", "test/repo", 1)

    mock_error_comment.assert_called_once_with("test/repo", 1, "PR too large")
