# PR Review Assistant 3 — CLAUDE.md

## Project Overview
AI-powered GitHub PR reviewer. Reads three standards documents (coding, architecture, security),
indexes them via RAG, then uses LangGraph + three specialist LLM agents to produce severity-rated,
file-level code review findings. Ships as a CLI tool, a GitHub webhook, and an MCP server.

## Stack
- **LLM**: Google Gemini by default; Anthropic Claude also supported. Switch via `LLM_PROVIDER` in `.env` (`gemini` or `anthropic`). Model selected via `LLM_MODEL`. Adding a new provider = one new file in `agents/providers/`.
- **RAG**: sentence-transformers (all-MiniLM-L6-v2) + ChromaDB
- **Orchestration**: LangGraph (StateGraph with Send() fan-out for parallel per-file review)
- **GitHub**: PyGitHub (fetch diffs + post inline comments)
- **CLI**: Typer + Rich
- **Webhook**: FastAPI + uvicorn
- **MCP**: FastMCP
- **Testing**: pytest + pytest-mock

## Repository Layout
```
rag/               RAG pipeline: load, embed, store, retrieve standards
agents/            Three specialist review agents: code_agent, architecture_agent, security_agent
agents/base_agent.py  Shared LLM call logic, diff annotation, severity resolution, progress output
agents/providers/  LLM provider abstraction: base interface + Gemini + Anthropic implementations
graph/             LangGraph state, nodes, workflow, and file filter
github_client/     GitHub API: fetch PR diffs, post inline/summary comments
output/            Pydantic models + Rich console + Jinja2 HTML formatters
cli/               CLI entry point (Typer)
webhook/           GitHub webhook server (FastAPI)
pr_mcp/            Custom MCP server (FastMCP) — named pr_mcp to avoid conflict with the 'mcp' library
standards/         The three rules documents — source of truth for RAG and all severity decisions
templates/         Jinja2 HTML report template
tests/             unit/ and integration/ pytest suites
```

## Environment Variables
| Variable | Default | Description |
|---|---|---|
| `LLM_PROVIDER` | `gemini` | LLM backend: `gemini` or `anthropic` |
| `LLM_MODEL` | `gemini-2.0-flash-lite` / `claude-sonnet-4-6` | Model name for the chosen provider |
| `LLM_CONCURRENCY` | `1` | Parallel LLM calls per provider (safe default for free-tier quotas; set 2–3 on paid plans) |
| `GOOGLE_API_KEY` | — | Required when `LLM_PROVIDER=gemini` |
| `ANTHROPIC_API_KEY` | — | Required when `LLM_PROVIDER=anthropic` |
| `GITHUB_TOKEN` | — | GitHub personal access token for fetching PR diffs and posting comments |
| `GEMINI_THINKING_MODEL` | `false` | Set `true` when using a Gemini thinking model (e.g. gemini-2.5-pro); disables thinking for forced function calling |

## How to Run

### Initial Setup
```bash
uv venv .venv
# Windows:
.venv\Scripts\Activate.ps1
# macOS/Linux:
source .venv/bin/activate

uv pip install -e ".[dev]"
cp .env.example .env
# Fill in GOOGLE_API_KEY (or ANTHROPIC_API_KEY) and GITHUB_TOKEN in .env
```

### Index the standards documents (one-time, or after updating standards/)
```bash
python -c "from rag.store import build_index; build_index()"
```

### CLI Review
```bash
# Console + HTML report (default)
python -m cli --pr-url https://github.com/owner/repo/pull/42

# Also post findings as inline GitHub PR comments
python -m cli --pr-url <url> --output console --output html --output github
```

### GitHub Webhook Server
```bash
# Activate .venv first (see Initial Setup), then:
uvicorn webhook.server:app --port 8000 --reload
# In a separate terminal:
ngrok http 8000
# Copy the HTTPS URL into GitHub repo → Settings → Webhooks
```

### MCP Server
```bash
python -m pr_mcp
```

### Tests
```bash
pytest --tb=short          # all tests
pytest tests/unit/         # unit tests only (no network calls)
pytest tests/integration/  # integration tests
```

## Key Design Decisions

### File Filter (graph/file_filter.py)
Two-tier system — controls which agents review each file:
- **Tier 1** (skip all agents): docs, binaries, compiled output, lock files, source maps
- **Tier 2** (skip code_agent only): config/data formats (JSON, YAML, XML, TOML, etc.) — architecture_agent and security_agent still run for infra context and secret detection
- Everything else → all three agents

### Severity Resolution (agents/base_agent.py)
Severity always comes from the standards files, never hardcoded by the LLM:
1. Jaccard word-overlap against retrieved rules — fast, works when LLM copies rule verbatim
2. ChromaDB semantic embedding lookup — handles paraphrased rule text
3. WARNING — absolute fallback when both lookups fail

### LangGraph Fan-out (graph/workflow.py)
`Send(node, {"current_file": file})` — passes only the current file to each parallel agent node. The main state is not copied per Send() call; LangGraph merges findings back via `operator.add` reducers defined in `PRReviewState`.

### PR State Guard (github_client/pr_fetcher.py)
Only open PRs are reviewed. Closed or merged PRs are rejected immediately after the GitHub API fetch with a clear error message, before any file fetching or agent work begins.


### Agent Prompts (agents/)
- All agents use `temperature=0` for deterministic output
- PREFER FALSE NEGATIVES: ambiguous cases are skipped rather than reported
- LINE NUMBERS: diff lines are pre-annotated with `[L<n>]` prefixes; agents read line numbers directly without computing offsets
- NAMING VIOLATIONS: reported at the declaration line only, not at usage/call sites

## Development Rules
- TDD: write test first, then implement
- All functions must have type hints and a one-line docstring
- Secrets in .env only — never hardcoded
- Inline comments explain WHY, not what
- Beginner-friendly error messages at runtime
- Update build_log.md after each phase
- No `__init__.py` files — project uses Python namespace packages (`namespaces = true` in pyproject.toml); directories are packages without marker files

## Severity Levels
| Level | Meaning | GitHub label |
|---|---|---|
| CRITICAL | Violates a hard rule (security hole, arch violation) | 🔴 |
| WARNING | Bad practice, likely to cause bugs | 🟡 |
| SUGGESTION | Style / improvement opportunity | 🔵 |
