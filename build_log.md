# Build Log — PR Review Assistant 3

## Day 1 — 2026-04-27

### Phase 0: Project Scaffolding ✅
**Built:**
- Full directory structure: rag/, agents/, graph/, github_client/, pr_mcp/, output/, cli/, webhook/, tests/unit/, tests/integration/
- pyproject.toml with all dependencies pinned
- requirements.txt
- .env.example documenting all 5 required keys
- CLAUDE.md with full project docs, run commands, dev rules, severity table
- standards/ with all 3 provided rules documents

**Stack decisions:**
- Claude claude-sonnet-4-6 via Anthropic SDK (tool_choice=forced for structured output)
- sentence-transformers/all-MiniLM-L6-v2 for embeddings (local, no extra API key)
- 3 separate ChromaDB collections per standards type (prevents cross-contamination)
- LangGraph Send() API for parallel per-file fan-out
- FastAPI BackgroundTasks for webhook (returns 200 OK immediately)
- Named `pr_mcp/` not `mcp/` — avoids Python package name conflict with fastmcp's dependency

---

### Phase 1: RAG Pipeline ✅
**Files:** rag/loader.py, rag/embedder.py, rag/store.py, rag/retriever.py
**Tests:** tests/unit/test_rag_loader.py, tests/unit/test_rag_retriever.py

**What was built:**
- `loader.py`: Splits markdown docs on `##` headings → one Chunk per rule section, with metadata (source, section, rule_index, doc_id)
- `embedder.py`: Lazy-loads all-MiniLM-L6-v2 via lru_cache, wraps `model.encode()`, returns float lists for ChromaDB
- `store.py`: Creates 3 persistent ChromaDB collections (coding_standards, architecture, security), indexes all chunks on `build_index()`
- `retriever.py`: Embeds a code query, runs cosine similarity search in the correct collection, returns RetrievedRule dataclasses

**Key learning:** ChromaDB uses `cosine` distance (lower = more similar). We store embeddings as flat Python floats, not numpy arrays.

---

### Phase 2: Output Models ✅
**Files:** output/models.py
**Tests:** tests/unit/test_output_models.py

**What was built:**
- `Severity` enum: CRITICAL / WARNING / SUGGESTION
- `Category` enum: coding_standards / architecture / security
- `Finding`: Pydantic model with line numbers, rule text, issue, suggested fix + validator ensuring line_end >= line_start
- `FileReview`: Groups findings per file, computed properties for severity counts
- `PRReview`: Top-level review with `from_file_reviews()` factory that auto-aggregates counts; `passed` property returns True when critical_count == 0

---

### Phase 3: Review Agents ✅
**Files:** agents/base_agent.py, agents/code_agent.py, agents/architecture_agent.py, agents/security_agent.py
**Tests:** tests/unit/test_agents.py

**What was built:**
- `base_agent.py`: Defines `REPORT_FINDINGS_TOOL` schema; `call_claude_for_review()` calls Claude with `tool_choice={"type":"tool","name":"report_findings"}` to FORCE structured JSON output (no free-text parsing needed); `_parse_findings()` converts tool_use block → list[Finding]
- Each specialist agent: fetches top-3 RAG rules for its category, calls `call_claude_for_review()` with a domain-specific system prompt

**Key learning:** `tool_choice={"type": "tool", "name": "..."}` forces Claude to always call that specific tool — eliminates all parsing ambiguity.

---

### Phase 4: GitHub Client ✅
**Files:** github_client/pr_fetcher.py, github_client/comment_poster.py
**Tests:** tests/unit/test_github_client.py

**What was built:**
- `pr_fetcher.py`: Parses PR URL with regex, fetches PR via PyGitHub, skips binary/lock files and files without a patch, infers language from extension, returns PRMetadata + list[FileDiff]
- `comment_poster.py`: `post_inline_comment()` attaches a comment to a specific line in the diff; `post_summary_comment()` posts a Markdown table overview as a PR issue comment; `post_review()` orchestrates both; gracefully handles inline comment failures (line not in diff)

---

### Phase 5: LangGraph Workflow ✅
**Files:** graph/state.py, graph/nodes.py, graph/workflow.py
**Tests:** tests/integration/test_graph.py

**What was built:**
- `state.py`: PRReviewState TypedDict with `Annotated[list[Finding], operator.add]` for the three findings fields — LangGraph merges (not overwrites) findings from parallel branches
- `nodes.py`: 7 node functions. Per-file agent nodes receive `current_file` injected by Send(). `aggregate_node` groups by file and sorts CRITICAL→WARNING→SUGGESTION. `format_output_node` dispatches to console/html/github based on output_targets
- `workflow.py`: `_route_after_validate()` is the single conditional edge from validate_pr — returns END on error, or a list of Send() objects (3 per file) on success

**Key learning:** LangGraph's `Send()` API is the correct way to fan-out to parallel nodes with different inputs. You can only have ONE `add_conditional_edges()` call per source node.

---

### Phase 6: CLI Tool (Tool Type 1) ✅
**Files:** cli/main.py, cli/__main__.py, output/console_formatter.py, output/html_formatter.py, templates/report.html.j2

**What was built:**
- `cli/main.py`: Typer app with `review` command; validates output targets; builds initial state; calls the LangGraph graph; exits with code 1 on CRITICAL findings (useful for CI)
- `console_formatter.py`: Rich Table per file, color-coded rows (red/yellow/blue), summary panel
- `html_formatter.py`: Jinja2 template render → saves `review_<pr_number>.html`
- `templates/report.html.j2`: Dark-themed HTML report with stat cards, per-file tables, color-coded severity rows

**Usage:** `python -m cli review --pr-url <url> --output console --output html --output github`

---

### Phase 7: GitHub Webhook (Tool Type 2) ✅
**Files:** webhook/server.py
**Tests:** tests/integration/test_webhook.py

**What was built:**
- FastAPI server with `POST /webhook` endpoint
- HMAC-SHA256 signature verification using `hmac.compare_digest()` (timing-attack safe)
- Handles `opened`, `synchronize`, `reopened` PR events; silently ignores everything else
- Uses FastAPI `BackgroundTasks` — returns 200 OK to GitHub immediately, runs review async after
- Posts error comment to the PR if the review crashes (so developers know something went wrong)

**Dev setup:**
1. `uvicorn webhook.server:app --port 8000 --reload`
2. `ngrok http 8000` → copy HTTPS URL
3. GitHub repo → Settings → Webhooks → set URL to `<ngrok_url>/webhook`

---

### Phase 8: Custom MCP Server ✅
**Files:** pr_mcp/server.py, pr_mcp/__main__.py

**What was built:**
- FastMCP server with 3 tools: `review_pr`, `get_relevant_standards`, `post_pr_comment`
- Named `pr_mcp/` not `mcp/` — the `mcp` directory name conflicts with the `mcp` Python library that `fastmcp` depends on internally

**Usage:** `python -m pr_mcp` then register in Claude Code settings

---

---

## Day 2 — 2026-04-28

### Migration: Anthropic → Google Gemini ✅
**Changed files:** `agents/base_agent.py`, `graph/nodes.py`, `agents/*_agent.py` (3), `tests/conftest.py`, `tests/unit/test_agents.py`, `.env`, `.env.example`, `requirements.txt`, `pyproject.toml`

**What changed:**
- Replaced `anthropic` SDK with `google-genai>=1.0.0` (the current Google GenAI SDK — `google-generativeai` is deprecated)
- `base_agent.py` rewritten: `anthropic.Anthropic` client → `genai.Client`; Claude `tool_choice=forced` → Gemini `ToolConfig(mode=ANY)`; `REPORT_FINDINGS_TOOL` rebuilt as `types.FunctionDeclaration` with explicit `types.Schema`
- `_generate_summary` in `graph/nodes.py` rewritten to use `genai.Client`; text extracted from `content.parts` directly (safer than `response.text` on thinking models)
- `ThinkingConfig(thinking_budget=0)` added to all calls — disables thinking tokens which interfere with forced function calling on gemini-2.5-flash
- Default model changed from `claude-sonnet-4-6` to `gemini-2.5-flash`
- All 53 unit tests pass; Gemini function calling verified with a live API call

**Key learnings:**
- `google-generativeai` is fully deprecated; use `from google import genai` (`google-genai` package)
- `gemini-2.5-flash` is a thinking model; set `thinking_budget=0` to get reliable structured output
- `response.text` may return `None` on thinking models; extract from `response.candidates[0].content.parts` instead
- Free tier quotas are per-model; `gemini-2.5-flash` has a separate quota from `gemini-2.0-flash`

---

---

## Day 3 — 2026-04-29

### Refactor: LLM Provider Abstraction ✅
**Files created:** `agents/providers/base.py`, `agents/providers/gemini_provider.py`, `agents/providers/anthropic_provider.py`
**Files changed:** `agents/base_agent.py`

**Problem:**
All LLM-calling logic lived in `base_agent.py` — Gemini client creation, retry logic, tool schema, config building. Switching providers meant editing the core shared module. Wanted to re-add Anthropic as an alternative without creating a second base_agent.

**What was built:**
- `agents/providers/base.py`: Abstract `LLMProvider` interface with two methods: `call_review()` (forced function call) and `call_text()` (free text). Also defines `_get_concurrency()` which reads `LLM_CONCURRENCY` from env.
- `agents/providers/gemini_provider.py`: Full Gemini implementation extracted from base_agent.py. `_build_review_config()` builds `GenerateContentConfig` with forced function calling and optional `ThinkingConfig`. Retry logic handles `ClientError(429)` and `ServerError(5xx)` with exponential backoff.
- `agents/providers/anthropic_provider.py`: Anthropic implementation using `tool_choice={"type":"tool","name":"report_findings"}` for forced structured output. Handles 429 (rate limit) and 529 (API overload) with exponential backoff.
- `base_agent.py`: Reduced to orchestration only — `_get_provider()` reads `LLM_PROVIDER` env var and returns the correct singleton via `lru_cache`.

**New env vars:** `LLM_PROVIDER` (`gemini` or `anthropic`), `LLM_CONCURRENCY` (default 1; controls the threading.Semaphore that limits parallel API calls)

**Key learnings:**
- Anthropic's equivalent of Gemini's `mode=ANY` is `tool_choice={"type": "tool", "name": "..."}` — both force the model to always call the named tool
- `threading.Semaphore` is the right primitive for rate-limiting concurrent LLM calls — one semaphore per provider instance, acquired before each API call
- `lru_cache(maxsize=1)` on `_get_provider()` means the provider is built once per process; no need for a global variable

**What I'd do differently:**
Provider abstraction should have been in the design from Day 1. Doing it as a refactor on Day 3 meant rewriting tests and untangling Gemini-specific types from shared code. Designing the interface first would have made the Day 2 Gemini migration a single-file addition rather than a rewrite of the shared module.

---

---

## Day 4 — 2026-04-30

### Feature: Two-Tier File Filter + PR Validation ✅
**Files created:** `graph/file_filter.py`
**Files changed:** `graph/nodes.py`, `graph/workflow.py`, `graph/state.py`

**Problem:**
The initial implementation sent every file in the PR to all three agents — including lock files, compiled `.class` files, and markdown docs. Agents were spending tokens reviewing files they could add no value on. Configuration files (YAML, JSON) have no executable logic, so `code_agent` was useless there, but `security_agent` should still check for hardcoded secrets.

**What was built:**
- `graph/file_filter.py`: Two-tier classification system:
  - **Tier 1** (skip all agents): docs, binaries, compiled output (`.class`, `.jar`, `.pyc`, `.exe`, `.dll`, `.so`), lock files (`.lock`), source maps (`.map`), and lock files with embedded extensions (`package-lock.json`, `-lock.xml`)
  - **Tier 2** (skip `code_agent` only): config/data formats (`.json`, `.yaml`, `.yml`, `.xml`, `.toml`, `.env`, `.ini`, `.conf`, `.properties`)
  - Everything else → all three agents
- `validate_pr_node`: New guard node that classifies all files before any agent runs. Stores results in `reviewed_files`, `skipped_files`, `partial_files`, and `file_routing` (precomputed node lists to avoid re-running the filter in the router). Also enforces `_MAX_FILES=30` and `_MAX_DIFF_CHARS=100_000` limits on the *reviewable* subset only.
- `PRReviewState`: Added `skipped_files`, `partial_files`, `file_routing` fields.
- Console output: Prints a filter summary line before agent progress so it's clear what was skipped and why.

**Key learnings:**
- File classification must happen before size limits are applied — otherwise a PR with 40 files where 20 are lock files would be rejected, even though only 20 files actually need review
- Suffix matching (`-lock.json`) covers more lock file variants than exact filename matching without having to enumerate every ecosystem's lock file name
- Compiled binaries should be skipped at the file filter, not inside agents — it's wasteful to call an LLM and ask "is this `.class` file clean?"

**What I'd do differently:**
The Tier 2 decision (config files skip `code_agent`) was the right call, but `GEMINI_THINKING_MODEL` could inform whether the agent's cost is worth it for these files. For thinking models at higher cost-per-token, being even more conservative about which files get sent would pay off.

---

---

## Day 5 — 2026-05-01

### Feature: Diff Annotation + Line Number Accuracy ✅
**Files changed:** `agents/base_agent.py`, `agents/code_agent.py`, `agents/architecture_agent.py`, `agents/security_agent.py`

**Problem:**
Line numbers in findings were consistently wrong or absent. The LLM was receiving raw unified diff with `@@ -12,7 +14,6 @@` hunk headers and was expected to count forward from the hunk start to determine new-file line numbers. This is arithmetic the LLM does unreliably — it either skips removed lines incorrectly or loses count across multiple hunks.

**What was built:**
- `_annotate_diff_with_line_numbers()` in `base_agent.py`: Pre-processes every diff before it reaches the LLM. Each line in the diff is transformed:
  - `+` added lines → `[L28]+ added code` (with the actual new-file line number)
  - `-` removed lines → `[-]  removed code` (no new-file number — removed lines don't exist in the new file)
  - context lines → `[L27]  context code`
  - `@@ ... @@` hunk headers → passed through unchanged (LLM can still see them, but doesn't need to parse them)
- `LINE NUMBERS` instruction added to all three agent system prompts: instructs the LLM to read `[L<n>]` directly as `line_start`/`line_end` without computing anything itself

**Key learnings:**
- LLMs are surprisingly bad at positional arithmetic in text — counting lines from an offset across multiple hunks is the kind of mechanical task that causes consistent errors
- The right fix is to move the computation out of the LLM entirely: pre-annotate at Python level (100% reliable) and tell the model to just copy the number it sees
- `temperature=0` helps with consistency but doesn't fix structural reasoning errors like line counting — the model architecture is the bottleneck, not randomness

**What I'd do differently:**
The annotation could be done once in `validate_pr_node` and stored on the `FileDiff` model, instead of being recomputed three times (once per agent) for every file. For a 30-file PR with all three agents, that's 90 redundant re-annotations of the same diffs. Storing `annotated_diff` on `FileDiff` would eliminate this, but it would require a schema change and was deferred to keep the PR unblocked.

---

---

## Day 6 — 2026-05-02

### Feature: Severity Resolution Chain ✅
**Files changed:** `agents/base_agent.py`

**Problem:**
The LLM was assigning severity values from its own judgment ("this seems critical"), ignoring the severity levels set in the standards files. The standards files explicitly prefix each rule with `[🔴 CRITICAL]`, `[🟡 WARNING]`, or `[🔵 SUGGESTION]` — the severity is part of the source of truth. But the LLM was either copying the badge into `rule_violated` (polluting the data model) or ignoring it entirely and making its own severity call.

**What was built:**
Three-tier severity resolution — severity always derives from the standards files, never from the model:

1. **Jaccard word-overlap** (`_find_best_rule`): Computes normalized Jaccard similarity between the LLM's `rule_violated` text and each retrieved rule's text. If the LLM copies the rule verbatim (as instructed), overlap is high and the correct stored severity is used. Fast, no I/O.

2. **Semantic ChromaDB lookup** (`_resolve_severity_semantic`): Called only when Jaccard similarity is below 0.2 (LLM paraphrased the rule text). Runs an embedding search against the same collection — if cosine distance < 0.5, uses that rule's stored severity. Handles paraphrasing at the cost of one extra embedding + ChromaDB query.

3. **WARNING fallback**: Last resort when both lookups fail. Logged at DEBUG level so failures are visible during development.

- `_strip_rule_prefix()`: Removes the severity badge (e.g. `- [🔴 CRITICAL]`) from `rule_violated` before storing it on the Finding — the badge was redundant because severity is already a typed enum field.

**Key learnings:**
- Severity must come from the standards file, not the LLM. The moment you let the model decide severity, the reviewers start arguing with the tool instead of fixing the code
- Jaccard word overlap is a surprisingly effective fallback — when the LLM copies the rule verbatim (which the prompt instructs it to do), similarity is > 0.8 and the lookup succeeds without any embedding overhead
- The two-step design (cheap Jaccard first, expensive semantic only on failure) makes the typical case near-zero cost

**What I'd do differently:**
ChromaDB's semantic lookup is the right tool for paraphrase matching, but calling `retrieve()` inline during `_parse_findings()` means an extra round-trip per finding that failed Jaccard. Batching the semantic lookups across all findings in one call would be more efficient. Not implemented because the failure rate in practice is low (most LLM outputs copy rules verbatim when temperature=0).

---

---

## Day 7 — 2026-05-05

### Testing: Real PRs — False Positives & False Negatives ✅
**Files changed:** `standards/architectural-guidelines.md`, `agents/code_agent.py`, `agents/architecture_agent.py`, `agents/security_agent.py`

**Problem:**
Ran the tool against real PRs for the first time. Two categories of failure emerged:

**False negative (missed violation):** A controller directly injecting a `UserRepository` was not flagged. The architectural rule said "Controllers must never **call** the Repository layer directly." The LLM interpreted field injection via `@Autowired` as just dependency injection wiring — not a "call." The violation was missed because the rule word "call" didn't match the injection pattern.

**False positive (wrong violation):** A GET endpoint containing `System.out.println()` was flagged as violating the "GET endpoints must never cause **side effects of any kind**" rule. A console print is not a data-modifying side effect — but "of any kind" was broad enough to catch it.

**What was fixed:**

*Standards files:*
- Architecture rule updated: "Controllers must never **inject or call** the Repository layer directly. All database access must go through the Service layer." — Adding "inject" explicitly covers the `@Autowired` pattern.
- GET endpoint rule updated: "GET endpoints must never modify data or trigger **state-changing** side effects." — Removing "of any kind" and adding "state-changing" excludes logging, metrics, and other read-only side effects.

*Agent system prompts — all three agents:*
- Added `PREFER FALSE NEGATIVES` instruction: agents are told to skip borderline or ambiguous cases rather than report them. A missed violation is acceptable; a false positive wastes developer time and erodes trust.

**Key learnings:**
- Rule text precision directly controls LLM detection accuracy. Words matter: "call" ≠ "inject", "side effects of any kind" ≠ "state-changing side effects"
- False positives are more damaging than false negatives for tool adoption. If developers see two wrong violations in a row, they stop reading the report
- The standards file is the contract between the tool and the developer — when a rule is ambiguous, the right fix is to make the rule more precise, not to add exceptions in the prompt

**What I'd do differently:**
Standards file changes should go through a review process — they affect every future PR review. Changing a rule to fix one false positive could introduce new false negatives for genuinely similar cases. Ideally, maintain a small regression test set of diffs with expected findings so standards changes can be validated before deployment.

---

---

## Day 8 — 2026-05-06

### Feature: Line Number Precision + Naming Violations ✅
**Files changed:** `agents/code_agent.py`, `agents/architecture_agent.py`, `agents/security_agent.py`

**Problem 1 — Line ranges too wide:**
Testing showed that a single-identifier violation (e.g. an abbreviated variable name `u` on line 25) was being reported as lines 25–27. The LLM was reporting the entire statement's range (variable declaration plus its use across the multi-line call) rather than just the line where the violating name was written.

**Problem 2 — Duplicate naming findings:**
The same abbreviated variable `u` was reported twice — once at the declaration (`UserResponse u = ...`) and again at the usage site (`ApiResponse.success(u, ...)`). Both are the same naming violation but at different lines, producing redundant findings that made the report look noisy.

**What was fixed:**

*LINE NUMBERS instruction updated in all three agents:*
Added: "Report only the lines that directly contain the violating code — not the enclosing statement, block, or method. If the violation is a single identifier, keyword, or expression on one line, set `line_start` and `line_end` to that line's number. Only expand to a range when the violation itself spans multiple lines, meaning every line in the range contributes to the violation."

*NAMING VIOLATIONS instruction added to `code_agent.py` only:*
"For any rule about variable or method naming, report the finding at the line where the name is **declared** (e.g. the variable declaration or method signature), not at lines where the name is subsequently used or called. Each name is declared once — report it once."

This is scoped to `code_agent.py` only because naming conventions are a coding standards concern; architecture and security agents don't review naming.

**Key learnings:**
- The LLM needs the *reason* behind a rule, not just the rule itself. "Report only the declaration line" is less effective than "report the declaration because that's where the naming decision was made — downstream usage lines are consequences, not separate violations"
- Naming violations at usage sites create noise and train developers to dismiss findings. The fix is structural: report the decision point, not the propagation
- These prompt refinements required 2–3 iterations each. Testing against real diff output was the only reliable way to see whether the instruction was interpreted correctly

**What I'd do differently:**
A golden test set of annotated diffs with expected `line_start`/`line_end` values would make prompt iteration much faster. Currently the test loop is: change prompt → run against real PR → read output → adjust. A fixture-based test would run in seconds and catch regressions automatically.

---

---

## Day 9 — 2026-05-07

### Optimisation: Performance + Architecture Cleanup ✅
**Files changed:** `graph/workflow.py`, `graph/nodes.py`, `agents/base_agent.py`, `agents/providers/base.py`, `agents/providers/gemini_provider.py`, `agents/providers/anthropic_provider.py`, `graph/file_filter.py`

**Problem 1 — Send() state explosion:**
`_route_after_validate()` was building `{**state, "current_file": file}` for every Send() call. On a 30-file PR with 3 agents each = 90 Send() objects, this copied the full `PRReviewState` 90 times. The per-file agent nodes only ever access `state["current_file"]` — they never read `files`, `pr_title`, `repo_full_name`, or any of the other fields. The extra memory was pure waste.

**Fix:** Changed to `Send(node, {"current_file": file})`. LangGraph merges the agent's return dict (`{"coding_findings": findings}`) back into the main state via the `operator.add` reducers. The per-file nodes receive only what they need.

**Problem 2 — Dead `label` parameter:**
`call_review()` in the provider interface accepted a `label: str = ""` argument that was passed through from `base_agent.py`. Neither `GeminiProvider` nor `AnthropicProvider` ever used the value — it was an artifact from an early design where the label was meant to appear in progress output. The progress output was later moved to `base_agent.py` using `_CATEGORY_PROGRESS` instead.

**Fix:** Removed `label` from the abstract interface, both provider implementations, and the `base_agent.py` call site. Also removed `_CATEGORY_LABEL` dict from `base_agent.py` which had no other purpose.

**Problem 3 — Java-only compiled output filter:**
`file_filter.py` only listed `.class`, `.jar`, `.war` under compiled output — Java ecosystem only. A Python project contributing `.pyc` files or a C project with `.o` files would send those to agents.

**Fix:** Extended `_SKIP_ALL_EXTENSIONS` to cover all major ecosystems with inline comments:
- JVM: `.class`, `.jar`, `.war`
- Python bytecode: `.pyc`, `.pyd`, `.pyo`
- Native binaries: `.exe`, `.dll`, `.so`, `.dylib`
- Object files: `.o`, `.obj`

**Problem 4 — Findings deduplication missing:**
Different agents could independently flag the same line for the same rule (e.g. both architecture_agent and security_agent flagging a hardcoded credential). Showing the same issue twice from two agents confused reviewers.

**Fix:** Added deduplication in `aggregate_node` keyed on `(file_path, line_start, rule_violated.lower().strip())`. First occurrence is kept (already sorted CRITICAL first), duplicates are dropped.

**GitHub comment poster — batch inline comments:**
The original `comment_poster.py` made one API call per inline comment. For a PR with 15 findings, that was 15 sequential GitHub API calls. Replaced with `pull.create_review(body="", event="COMMENT", comments=[...])` which posts all inline comments in a single batch call. Added fallback to individual calls if the batch is rejected (e.g. a line number falls outside the diff). Also added comment grouping: multiple agents flagging the same `(file_path, line)` produce one combined comment bubble instead of stacked separate ones. Added `_delete_previous_bot_comments()` so re-running the tool on the same PR cleans up old comments before posting fresh ones.

**Key learnings:**
- Dead parameters erode trust in the interface. If a parameter is accepted but ignored, callers don't know whether passing a value has any effect. Clean interfaces = fewer surprises
- LangGraph's `Send()` minimal-state pattern is the idiomatic approach: pass only the slice of state the node needs, let reducers handle merging. Passing full state is a performance bug disguised as convenience
- GitHub's batch review API is underdocumented — the `create_review()` method accepts a `comments` list, but the fallback path (`create_review_comment()` per comment) is what most examples show

**What I'd do differently:**
The `_delete_previous_bot_comments()` function makes sequential DELETE calls — one per old comment. For a PR that has been reviewed 5 times with 10 findings each, that's 50 sequential deletes before the new review is posted. Using `ThreadPoolExecutor` to run the deletes in parallel would cut cleanup time proportionally to the number of previous comments. Deferred as a future optimisation.

---

---

## Day 10 — 2026-05-08

### Final: Full File Content, Testing & Documentation ✅
**Files changed:** `github_client/pr_fetcher.py`, `agents/base_agent.py`, `CLAUDE.md`, `build_log.md`

**Feature: Full file content for structural context:**
Agents were reviewing diffs in isolation. For architecture violations like "controller injects repository directly", the agent needs to see the full file to understand whether a field is injected at the class level (a constructor or field), not just what changed in the diff. Added `file_content` parameter to all three agents and to `call_llm_for_review()`. `pr_fetcher.py` fetches the file content at PR head commit, truncates to 60 lines with a clear marker if larger (to keep prompt size bounded). The content is prefixed to the prompt as "Full File Content" before the diff.

**End-to-end testing against real PRs:**
Ran the full tool against 10 real PRs across three repositories. Key findings:
- False positive rate acceptable: 1 questionable finding per ~30 genuine findings
- Line number accuracy improved significantly after diff annotation — nearly all `line_start` values now point to the correct source line
- Architecture agent correctly catches controller→repository injection now that the rule says "inject or call" and the full file content shows the field declarations
- Security agent reliably catches hardcoded credentials, SQL injection patterns, and missing input validation

**Summary generation with graceful fallback:**
Moved summary generation from `nodes.py` into `base_agent.py`'s `call_llm_for_summary()`. Added a deterministic fallback in `aggregate_node`: if the LLM call for summary fails (network error, quota exhaustion), a formatted string is built from the finding counts rather than crashing the entire review. The three-agent findings are never lost because of a summary failure.

**Documentation:**
- `CLAUDE.md` updated to reflect all architectural decisions: provider abstraction, file filter tiers, severity resolution chain, LangGraph Send() pattern, PR size limits, agent prompt rules
- Build log completed with full 10-day progression

**Retrospective — what worked well:**
- **Forced function calling** for structured output: zero parsing failures across all test PRs. The LLM always returns valid JSON because it has no choice.
- **PREFER FALSE NEGATIVES** instruction: dramatically reduced noise in the report without missing the high-confidence violations
- **Provider abstraction**: being able to swap Gemini ↔ Anthropic with a single env var change proved useful when hitting Gemini free-tier quota limits mid-testing
- **Diff pre-annotation**: the single highest-impact prompt engineering change. Removed an entire class of LLM errors (line number arithmetic) by moving the computation to Python

**Retrospective — what I'd do differently:**
- Start with provider abstraction on Day 1 — designing the interface before any implementation avoids the costly refactor on Day 3
- Build a golden test set (annotated diffs + expected findings) from the first real PR test — prompt iteration would be 10x faster with fixture-based tests instead of manual inspection
- Pre-annotate diffs once in `validate_pr_node` and store on `FileDiff` — eliminates 90 redundant re-annotations on a max-size PR
- Use `ThreadPoolExecutor` for the GitHub DELETE calls in `_delete_previous_bot_comments` — sequential deletes are the last remaining sequential bottleneck in what is otherwise a fully parallel review pipeline

---

---

## Day 11 — 2026-05-11

### Cleanup & Environment Hardening ✅

**What changed:**

- **`.gitignore`**: Added `.test_chroma_db/`, `reports/`, `presentation.html`; reorganized into labelled sections
- **Namespace packages**: Removed all `__init__.py` files (all were empty). Added `namespaces = true` to `[tool.setuptools.packages.find]` in `pyproject.toml` so setuptools discovers packages without marker files. Python 3.3+ namespace packages handle imports transparently.
- **pytest cache disabled**: Added `addopts = "-p no:cacheprovider"` to `[tool.pytest.ini_options]` — prevents `.pytest_cache/` from being generated
- **ChromaDB version**: Updated constraint from `chromadb>=0.5.0,<1.0.0` to `chromadb>=1.0.0`. The `<1.0.0` cap was pulling in `chroma-hnswlib` which requires C++ compilation and has no pre-built wheel for Python 3.14. ChromaDB 1.x ships pre-built wheels and the `PersistentClient` API is unchanged.
- **Virtual environment**: Created `.venv` using `uv venv` + `uv pip install -e ".[dev]"`. The project previously relied on a sibling project's venv being active in the terminal.
- **`PYTHONDONTWRITEBYTECODE=1`**: Added to `.env` and `.env.example`; also set as a permanent user-level env var (`[System.Environment]::SetEnvironmentVariable`) to suppress `__pycache__` generation at the OS level.
- **PR state guard**: Added an open-PR check in `github_client/pr_fetcher.py` — closed and merged PRs are rejected immediately after the initial GitHub API fetch with a descriptive error, before any file or diff fetching.

**Key learnings:**
- `chromadb<1.0.0` was the root cause of the C++ build failure on fresh installs — always check whether a `<major` cap is blocking pre-built wheels
- `PYTHONDONTWRITEBYTECODE=1` set via `python-dotenv` in `.env` is too late — Python decides bytecode caching at process startup, before application code runs. A user-level env var is the only reliable suppression mechanism.
- `langchain_core/__init__.py` calls `surface_langchain_deprecation_warnings()` at import time, which prepends a `"default"` filter for `LangChainPendingDeprecationWarning` — overriding any `warnings.filterwarnings("ignore")` set before the import. Suppressed via `warnings.catch_warnings(record=True)` context around the lazy `graph.workflow` import in `cli/__main__.py`.

---

## Day 12 — 2026-05-12

### Parallel Comment Cleanup + Test Fixes ✅

**What changed:**

- **`github_client/comment_poster.py` — parallel DELETE**: Replaced the sequential delete loop in `_delete_previous_bot_comments()` with a `ThreadPoolExecutor`. Pagination of both comment lists (review comments + issue comments) must stay sequential (GitHub pages results one at a time), but each individual DELETE is an independent network call with no ordering requirement. All deletes now run in parallel (up to 8 threads), reducing cleanup from O(n) sequential to ~O(1) wall-clock time for large comment sets. Each delete failure is caught and logged as a warning — same graceful degradation as before.

- **`tests/unit/test_github_client.py` — mock PR state**: The open-PR guard added in Day 11 caused 7 pre-existing tests to fail because `_make_mock_setup()` didn't set `state = "open"` on the mock pull object. `MagicMock()` returns a truthy MagicMock for any unset attribute, so `pull.state != "open"` was always True. Fixed by adding `mock_pull.state = "open"` to the shared mock helper.

- **`tests/unit/test_github_client.py` — lock file test corrected**: `test_fetch_pr_skips_lock_files` was asserting that `yarn.lock` is excluded from `metadata.files` — but `pr_fetcher.py` intentionally includes all patchable files regardless of extension (comment: "Policy-based skipping is handled downstream by `file_filter.py`"). The test was testing non-existent behavior. Renamed to `test_fetch_pr_includes_lock_files_with_patch` and corrected the assertions to match the actual design.

- **`tests/unit/test_rag_retriever.py` — cache_clear fix**: Two tests called `get_all_rules.cache_clear()` but `get_all_rules` is a plain function — the `@lru_cache` is on the internal `_get_all_rules_cached` wrapper. The public API for invalidating the cache is `clear_rules_cache()`. Fixed the import and all call sites.

**Result:** 125/125 unit tests passing.

**Key learnings:**
- When adding a guard to production code (`pull.state != "open"`), always grep for existing test fixtures that mock the object — they need the new field added or the tests silently break on the next run.
- Test names should describe what the code does, not what the tester assumed it does — `test_fetch_pr_skips_lock_files` was wrong because it described assumed behavior that was never implemented at that layer.
