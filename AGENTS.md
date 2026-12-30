# AGENTS.md

Guide for coding agents working in this repo.

## What this is

A mock customer-support agent for Northwind Outfitters. It calls Gemini, runs four local tools (order lookup, refund, help-center search, support escalation), and exports OpenInference traces to Arize AX. One customer turn is one trace. Turns that share a `session.id` form one session.

## File map

- `config.py`: `GEMINI_MODEL` and `PROJECT_NAME` (`support-agent`). No secrets.
- `tracing_setup.py`: Arize registration, Gemini instrumentor, last-LLM parent hook, `shutdown()`.
- `agent/support_agent.py`: `run_turn` (AGENT span), `run_one_turn` (session attributes, history, limiter wait), `_generate` (retry loop), rolling-window rate limiter, `run_session`.
- `agent/prompts.py`: baseline and candidate system prompts, and `current()`, which loads from Prompt Hub when `ARIZE_PROMPT_LABEL` is set. No tracing imports.
- `agent/tools.py`: four `@tracer.tool` functions and the `TOOLS` map.
- `agent/catalog.py`: offline order and help-center logic. No tracing imports.
- `agent/data/`: `orders.json`, `kb.json`.
- `chat.py`: terminal chat (`-m` for one turn). `/good` and `/bad` send feedback.
- `observe/arize_rest.py`: the one REST v2 helper (`request`, `find_named`). Use it; do not write another.
- `observe/feedback.py`: thumbs up/down plus notes on the AGENT span, through `POST /v2/spans/annotate`. `/bad` also adds the span to the queue "Support Agent Queue".
- `observe/setup_evals.py`: LLM-judge evaluators and the three online-eval tasks. `--dry-run`, idempotent by name. A task or evaluator that already exists is reused, not updated.
- `observe/push_prompt.py`: saves the system prompt to Prompt Hub and sets a label.
- `experiments/`: `cases.json`, `scoring.py` (pure checks), `run_experiment.py` (runs the real agent, logs an Arize experiment).
- `docs/arize-tour.md`: hands-on tour of the Arize features this repo exercises.
- `first_trace.py`: one Gemini call, then flush.
- `simulate_traffic.py`: scripted sessions for six personas.
- `observe/setup_observability.py`: dashboard, metrics, and monitors through Arize GraphQL or REST.
- `tests/`: offline pytest suite. `conftest.py` (fake keys, network block, in-memory spans, fixtures), `fakes.py` (Gemini, Arize, clock, span helpers), and `test_<area>.py` files: tracing_setup, spans, retry, rate_limiter, tools, catalog, data_files, chat, entry_points, prompts, arize_rest, feedback, experiments, observe_scripts.
- `.github/workflows/tests.yml`: runs `uv run pytest` on every push, with no secrets.
- `.env.example`: names of the required variables. Copy to `.env`.

## Commands

Run from the repo root. Prefix live commands with `doppler run --`, since Doppler is configured here.

- `uv sync`: install dependencies into `.venv`.
- `uv run python first_trace.py`: one live Gemini call. Uses quota and sends a trace.
- `uv run python chat.py [--user U] [-m MESSAGE]`: live chat. `-m` runs one turn and prints the reply; use it to test as an agent. Uses quota and sends a trace.
- `uv run python simulate_traffic.py [--count N] [--mode normal|bad-day] [--sleep S]`: live sessions. Default is 6 (one per persona). `--count` cycles personas. `--mode bad-day` runs only `slow_tool` and `tool_error`. `--sleep` is seconds between sessions (default 0.4).
- `uv run python observe/setup_evals.py [--dry-run] [--sampling 0.25] [--session-sampling 0.5] [--patch-existing]`: evaluators and online-eval tasks. Judges spend Gemini quota.
- `uv run python observe/push_prompt.py [--dry-run] [--source baseline|candidate] [--label production]`: Prompt Hub.
- `uv run python experiments/run_experiment.py [--dry-run] [--prompt baseline|candidate] [--limit N]`: live agent, 2 to 5 Gemini calls per case.
- `uv run python observe/setup_observability.py [--dry-run]`: creates the dashboard and monitors, and moves existing monitors to a 24 hour window. Needs a project that already has traces. Set `ARIZE_GRAPHQL_URL` to override the GraphQL host.
- `uv run pytest`: offline tests. No keys, no network, no Doppler. CI (`.github/workflows/tests.yml`) runs the same command on every push.

Set `ARIZE_DEBUG=1` to print spans locally and export them one at a time.

## Hard rules

- Call `get_tracer()` before any `google.genai` import. The instrumentor only wraps clients created after it is installed.
- Tool functions use `@tracer.tool`. Tool spans carry `tool.name`, `tool.description`, `tool.parameters`.
- `_run_tool` wraps each call in `use_last_llm_parent()`. The TOOL span is parented under the last finished LLM span, not under the AGENT span.
- Every turn runs inside `using_attributes` with `session_id` and `user_id`. `run_one_turn` does this, and `run_session` and `chat.py` both use it. Do not call `run_turn` directly for live work: the limiter wait lives in `run_one_turn`, outside the AGENT span.
- Call `shutdown()` (or `get_provider().force_flush()`) before the process exits, or spans can be lost.
- The Gemini client is created with `HttpRetryOptions(attempts=1)`. `_generate` owns retries. Do not raise the SDK attempts, or retries stack.

## Span tree

Derived from `agent/support_agent.py`, `agent/tools.py`, and `tracing_setup.py`:

```
AGENT run_turn
├── CHAIN gemini.generate_content.attempt   (one per Gemini attempt)
│   └── LLM GenerateContent                 (from the Gemini instrumentor)
│       └── TOOL <tool name>                (parented under the LLM span)
└── CHAIN gemini.retry.backoff              (only after a retryable failure)
```

The `run_turn` span name comes from the function name. Attempt spans carry `retry.attempt` and `retry.max_attempts`. Failed attempts also carry `error.type` and, when there is a status, `http.response.status_code`. Backoff spans carry `retry.backoff_ms`.

Feedback: `/good` and `/bad` in `chat.py` annotate the root `run_turn` span (`last_turn()` returns its trace and span ids). The rating sends only a `label`; the API rejects `score` on a categorical config. Spans can take 30 s or more to become queryable, so the queue retries on 404.

Setup scripts find things by name and reuse them, so they are safe to re-run. Run `--dry-run` first. Writes to Arize need the user's go-ahead.

Prompt source: with `ARIZE_PROMPT_LABEL` unset the agent uses the local prompt and never touches the network. Each turn's metadata holds `scenario`, `prompt_name`, `prompt_version`. Prompt text must not contain braces (Prompt Hub uses F_STRING).

Experiment turns use scenario `experiment`. The eval task filters and new monitors exclude it, so keep that scenario name.

## Secrets

- Never print, log, echo, or commit API keys or their values.
- Names: `ARIZE_API_KEY`, `ARIZE_SPACE_ID` (base64 space id, not the space name), `GEMINI_API_KEY`.
- `.env` is gitignored. Do not add real values to `.env.example`, `config.py`, or any tracked file.
- Do not ask the user to paste keys into chat.

## Quotas and cost

- Gemini free tier for `gemini-3.5-flash-lite`: 15 requests per minute, 500 per day (resets at midnight Pacific). The limiter allows 14 requests per rolling 60 s (`GEMINI_RATE_LIMIT_PER_MINUTE`, `0` disables). Every attempt counts, retries included. `run_one_turn` waits for `TURN_RESERVE` (4) free slots before the AGENT span opens; `_generate` re-checks one slot per attempt as a fallback.
- Arize online evals use the same Gemini key, so they consume the same quota.
- Prefer `uv run pytest`. Run live scripts only when the user asks or when verifying tracing changes.
- Arize free plan (user-reported): 25k spans per month, 15-day retention. GraphQL mutations are rejected on free plans, so use REST, the SDK, or MCP.

## Arize access

- MCP server `arize-ax` at `https://api.arize.com/mcp`. Sign in with OAuth through `/mcp` in the client.
- `ax` CLI is installed at `~/.local/bin/ax`. It is not a project dependency.
- The MCP server has no confirmation step. Ask the user before any delete or other destructive call.

## Conventions

- After changing `agent/`, `tracing_setup.py`, `observe/`, or `experiments/`, run `uv run pytest`.
- New behaviour gets a test in `tests/test_<area>.py`.
- Tests never call live services. Use the fixtures and fakes in `tests/`.
- When commands, flags, or setup steps change, update `README.md` in the same change.
- Keep secrets out of `config.py`. It holds only non-secret settings.
- Do not commit `.env`, `friction-log.md`, `.agents/`, `.arize-tmp-traces/`, or `skills-lock.json`. They are gitignored or local-only.
- Keep `CLAUDE.md` as `@AGENTS.md`. Put agent guidance here.
