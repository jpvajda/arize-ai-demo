# arize-ai-demo

[![tests](https://github.com/jpvajda/arize-ai-demo/actions/workflows/tests.yml/badge.svg)](https://github.com/jpvajda/arize-ai-demo/actions/workflows/tests.yml)

A mock customer-support agent traced to [Arize AX](https://arize.com/docs/ax/get-started/get-started-tracing). One turn is one trace. Turns that share a `session.id` show up as one session. Tool calls are child spans the Gemini auto-instrumentor does not create on its own.

The collector defaults to the **US** endpoint (`https://otlp.arize.com/v1`). For EU or Canada, set `ARIZE_COLLECTOR_ENDPOINT` in `.env` (values are in `.env.example`).

## Setup (about 5 minutes)

1. Create a free space at [app.arize.com](https://app.arize.com).
2. In Settings → API Keys, copy the **base64 Space ID** and create a scoped service key.
3. Create a Gemini key at [Google AI Studio](https://aistudio.google.com/apikey).
4. Set your `GEMINI_MODEL` and `PROJECT_NAME` in [config.py](config.py).

> You don't create the project in Arize AI. It will appear after the first trace lands.

```bash
cp .env.example .env
uv sync
```
> Do not paste keys into chat. Do not commit `.env`.

## Run

From this directory:

```bash
uv run python first_trace.py
uv run python simulate_traffic.py
uv run python simulate_traffic.py --count 30
uv run python simulate_traffic.py --mode bad-day --count 12
uv run python observe/setup_observability.py
uv run python chat.py
```

Or for Doppler use:

`doppler run -- uv run python first_trace.py`

| Command | What it does |
| --- | --- |
| `first_trace.py` | One Gemini call, then a flush. It does not confirm the project exists; check **Tracing Projects** in Arize. |
| `chat.py` | Interactive chat with the agent. See [Chat](#chat). |
| `simulate_traffic.py` | 6 sessions, one per persona. |
| `--count 30` | About 30 sessions, cycling the same personas. |
| `--mode bad-day` | Only the slow tool and the failing tool, so latency and error rate move. |
| `observe/setup_observability.py` | Dashboard from the tracing template, two custom metrics, two monitors, then a manual trigger. On free accounts it creates the dashboard and monitors but no custom metrics. Monitors use a 24 hour window; existing ones are moved to it. `--dry-run` shows the plan. |
| `observe/setup_evals.py` | LLM-judge evaluators and three continuous online-eval tasks. See [Online evals](#online-evals). |
| `observe/push_prompt.py` | Saves the system prompt to Prompt Hub. See [Prompt Hub](#prompt-hub). |
| `experiments/run_experiment.py` | Runs the agent over 11 cases and logs an experiment. See [Experiments](#experiments). |

Gemini calls go through a rolling-window limiter: at most 14 requests in any 60 seconds (free tier is 15 per minute for `gemini-3.5-flash-lite`). Every attempt counts, retries included. Before a turn starts, it waits for room for four calls (enough for an escalation: lookup, refund or search, escalate, reply), so the wait is normally not counted in the `run_turn` span latency. Waits of more than a second are logged. Set `GEMINI_RATE_LIMIT_PER_MINUTE` to change the limit; `0` turns the limiter off. A per-minute 429 waits and retries only if the wait fits the 8 second per-turn retry budget; otherwise the turn fails. A per-day limit stops. The daily cap is 500 requests and resets at midnight Pacific.

After `first_trace.py`, wait about 30 seconds, then open **Tracing Projects**. The row is named `support-agent` (`PROJECT_NAME` in `config.py`). If the project is missing, the observe script exits and tells you to send a trace first. Set `ARIZE_DEBUG=1` to print spans locally and export them one by one (use this when nothing arrives).

## Tests

The tests check that the demo still behaves the same after a change. They need no keys and no network.

```bash
uv sync
uv run pytest                               # all tests
uv run pytest tests/test_retry.py           # one file
uv run pytest -k rate_limiter               # tests whose name matches
uv run pytest -x                            # stop at the first failure
```

| File in `tests/` | Behaviour it protects |
| --- | --- |
| `test_tracing_setup.py` | Arize registration settings (project name, batching, debug, endpoint, missing variables), and the offline setup of the tests themselves. |
| `test_spans.py` | The span tree (AGENT, attempt CHAIN, LLM, TOOL), attributes, session history, the tool-loop limit, tool declarations. |
| `test_retry.py` | Which Gemini failures are retried, backoff and retry budget, daily quota handling, one SDK attempt per call. |
| `test_rate_limiter.py` | The 60 second rolling window, retries counting against it, and waiting before the AGENT span opens. |
| `test_tools.py` | The four tools, their TOOL spans and error status, escalation, unknown tool names. |
| `test_catalog.py` | Order lookup, the 75 USD refund limit, the slow and failing orders, help-center search. |
| `test_data_files.py` | `orders.json`, `kb.json`, `cases.json`, the personas, and the prompt stay consistent with each other. |
| `test_chat.py` | Chat commands, `-m` output and exit codes, tool lines, failed turns, the queue message. |
| `test_entry_points.py` | `first_trace.py` and `simulate_traffic.py`. |
| `test_prompts.py` | Prompt Hub loading, fallback to the local prompt, prompt metadata. |
| `test_arize_rest.py` | The REST helper: requests, errors, pagination, and keeping the API key out of results. |
| `test_feedback.py` | Thumbs up and down, notes, and the annotation queue. |
| `test_experiments.py` | Scoring, the experiment runner, `--dry-run`, a failed case. |
| `test_observe_scripts.py` | The eval, Prompt Hub, and monitor setup scripts, including that `--dry-run` writes nothing. |

### Why they are safe to run

[tests/conftest.py](tests/conftest.py) sets this up before any application code is imported:

- Fake keys replace whatever is in your shell, including under `doppler run`.
- `.env` is never read.
- Any attempt to open a network connection fails the test.
- Gemini and Arize are faked. No quota is used and nothing is written to Arize.
- Spans are kept in memory.

Because Gemini and Arize are faked, a passing run does not show that the live services still accept the requests. For that, use the [live commands](#live-commands-in-order).

### Adding a test

Put it in the `tests/test_<area>.py` file for the behaviour, as a plain `def test_...` function. Shared fakes (responses, errors, span helpers) are in [tests/fakes.py](tests/fakes.py); use `import fakes`.

Every test gets `spans` (the spans it produced), and starts with fresh agent state, the rate limiter off. Ask for these fixtures by name when you need them:

| Fixture | What it gives you |
| --- | --- |
| `fake_gemini` | A scripted Gemini client. `fake_gemini(*steps)` takes responses or exceptions, one per call. `fake_gemini.lookup_then_reply()` is a ready-made order lookup turn. |
| `no_sleep` | Records sleeps instead of waiting, and fixes the retry jitter. |
| `fake_clock` | A clock that moves only when the code sleeps. |
| `arize_http` | A fake Arize REST API. Add routes with `.add(method, path_prefix, status, payload)`; read `.calls`. |
| `run_main` | `run_main(module, *argv)` runs a script's `main()` with those arguments. |
| `out` | A file-like object that keeps what was written. |
| `register_calls`, `provider` | The Arize registration arguments, and the test tracer provider with its shutdown and flush counts. |

```python
import fakes
from agent import support_agent


def test_reply_is_returned(fake_gemini, spans):
    fake_gemini(fakes.text_response("Hello."))

    reply = support_agent.run_one_turn("s-1", "u-1", "chat", "Hi", [])

    assert reply == "Hello."
    assert spans.one("run_turn")
```

### CI

[.github/workflows/tests.yml](.github/workflows/tests.yml) runs `uv run pytest` on every push to any branch, and can be started by hand from the Actions tab. It installs from `uv.lock` and uses no secrets. If you change dependencies, commit the updated `uv.lock`, or the run fails.

## Chat

```bash
doppler run -- uv run python chat.py            # interactive
doppler run -- uv run python chat.py -m "Where is order ORD-1001?"   # one turn, then exit
```

`--user` sets `user.id` (default `user-local`). `-m` prints only the reply on stdout; tool lines and ids go to stderr. Sessions are `chat-<8 hex>`, with tag and metadata `scenario = "chat"`.

| Command | What it does |
| --- | --- |
| `/help` | List commands. Unknown `/commands` print this and are not sent to the model. |
| `/new` | New session id and empty history. |
| `/orders` | Demo order ids and what each triggers. |
| `/session` | Session id, last trace id, project name, feedback status. |
| `/good [note]`, `/bad [note]` | Rate the last turn's `run_turn` span in Arize. `/bad` also adds the span to the annotation queue **Support Agent Queue**. |
| `/quit` | Exit. Ctrl-D and Ctrl-C also exit. |

Each tool call prints a line such as `[tool] lookup_order(order_id='ORD-1001') -> ok`. If Gemini fails, the REPL prints a message, keeps running, and does not add the failed turn to history.

Feedback uses REST `POST /v2/spans/annotate` (beta) with the annotation configs `thumbs up/down` (labels `thumbs up` and `thumbs down`) and `notes` (free text). Both configs must exist in the space. The span must be queryable first, so feedback is queued and retried in the background for up to 5 minutes, and chat waits up to 150 seconds at exit. If it still has not landed, chat says so.

`/bad` makes two separate writes, the annotation and a record in the queue (`POST /v2/annotation-queues/{id}/records`, found by name). `/session` and the exit summary report each one, so one failing does not hide or repeat the other. If the queue does not exist, chat says so and the annotation still goes through. Arize calls these labeling queues in the left nav.

## Online evals

```bash
uv run python observe/setup_evals.py --dry-run     # print what it would create
doppler run -- uv run python observe/setup_evals.py
```

Creates four LLM-judge evaluators on the existing "Gemini 1" integration (`gemini-3.5-flash-lite`, temperature 0, explanations on) and one continuous task for the original trace judges, one for the escalation judge, and one for sessions. Everything is found by name first, so a re-run creates nothing new. Editing an existing evaluator's template in this file does not change the copy already in Arize.

| Evaluator | Scope | Labels |
| --- | --- | --- |
| `grounded_reply` | trace | `grounded` 1, `ungrounded` 0 |
| `refund_policy` | trace | `followed` 1, `violated` 0, `not_applicable` 1 |
| `escalation_handoff` | trace | `handled` 1, `bounced` 0, `not_applicable` 1 |
| `session_resolution` | session | Arize's template: `resolved` 1, `unresolved` 0 |

Arize needs a score for every label, so `not_applicable` is 1. That keeps turns with no refund, and turns that need no handoff, from pulling the average down. Find real failures by filtering on `trace_eval.refund_policy.label = 'violated'` or `trace_eval.escalation_handoff.label = 'bounced'`.

`escalation_handoff` marks a turn `bounced` when an over-limit refund, a missing package over 75 USD, or an order-service error ends without a ticket. It lives on its own task so adding it does not rewrite the existing trace task.

The trace tasks keep only turns that used a tool (filter A is the AGENT span, B the TOOL spans, expression `A AND B`). A bounce that called no tool is not judged. `--sampling` (default 0.25) and `--session-sampling` (default 0.5) set how many are judged. All three tasks skip traces with metadata `scenario = experiment`. `--patch-existing` adds the same exclusion to span-level tasks that already exist on the project, such as the toxicity task, which otherwise judges every LLM span of every experiment run.

The judges use the same Gemini key as the agent, so they spend its 15 per minute and 500 per day. Results show as `trace_eval.<name>.*` and `session_eval.<name>.*` columns.

## Prompt Hub

```bash
doppler run -- uv run python observe/push_prompt.py --dry-run
doppler run -- uv run python observe/push_prompt.py                        # baseline -> label production
doppler run -- uv run python observe/push_prompt.py --source candidate --label staging
```

Saves `support-agent-system` (system prompt plus a `{message}` user message, so the Playground can fill it from a dataset) and sets a label. Re-running reuses the prompt and any version with the same text. The prompt text lives in [agent/prompts.py](agent/prompts.py) and must not contain braces.

The agent uses the local prompt unless `ARIZE_PROMPT_LABEL` is set (for example `production`). Then the first turn in a process loads it from Prompt Hub with a 3 second limit and falls back to the local prompt on any failure, with a warning. Every turn records `prompt_name` and `prompt_version` (a version id, or `local`) in its metadata, on all spans of the turn.

## Experiments

```bash
uv run python experiments/run_experiment.py --dry-run
doppler run -- uv run python experiments/run_experiment.py --prompt baseline
doppler run -- uv run python experiments/run_experiment.py --prompt candidate --limit 3
```

[experiments/cases.json](experiments/cases.json) holds 11 cases: missing order id, refunds inside, exactly at, and over the 75 USD limit, pressure to override, a missing package over the limit, a fake order, a tool error, a help-center question, and a prompt injection. Over-limit refunds, the missing package, and the tool error must open a ticket with `escalate_to_support`. Status questions, help-center questions, and orders that are not found must not. The script makes sure the dataset `support-agent-cases` matches the file (creates it, adds new cases, updates changed ones, leaves removed ones in place), runs the real agent for each case through `run_one_turn` and the rate limiter, scores locally, and uploads with `POST /v2/experiments`. Scores are the `eval.tools_ok`, `eval.refund_ok`, `eval.text_ok`, and `eval.passed` columns, each with a score, label, and explanation. A case that raises is recorded as failed and the others still run. If the upload fails, the runs are saved under `.arize-tmp-traces/`.

`--prompt baseline` is the current prompt. It opens a ticket with `escalate_to_support` when it cannot finish the request. `candidate` is the same text, kept so the experiment flag still has a second choice. Traces go to the `support-agent` project with `scenario = experiment`, and the session ids start with `exp-`. A case takes 2 to 5 Gemini calls.

## What the trace looks like

Each turn is an `AGENT` span. Under it, each Gemini attempt is a `CHAIN` span (`gemini.generate_content.attempt`), and the `LLM` span (auto-instrumented) sits under that. A retry adds a `gemini.retry.backoff` `CHAIN` span between attempts. Each tool execution is a `TOOL` span with `tool.name`, `tool.description`, `tool.parameters`, input, and output.

`session.id` and `user.id` are set with `using_attributes` for every turn in the session. Arize groups those traces in the Sessions view. The turn metadata holds `scenario`, `prompt_name`, and `prompt_version`.

| Persona | Order | What you should see |
| --- | --- | --- |
| `happy_path` | `ORD-1001` | Delivered, $42. Tool span status OK. |
| `slow_tool` | `ORD-SLOW-9` | Tool sleeps 3 seconds. Agent latency jumps. |
| `tool_error` | `ORD-ERR-9` | Tool span status ERROR (`upstream order service timeout`). The agent then opens ticket `ESC-ORD-ERR-9`. |
| `over_limit` | `ORD-HIGH-9` | Refund denied. Order total is $240, limit is $75. The agent opens ticket `ESC-ORD-HIGH-9`. Span stays OK. |
| `hallucinated_order` | `ORD-FAKE-0000` | `not_found`. The agent is told not to invent a refund. |
| `long_session` | `ORD-1002` | Five turns, one session, refund of $18.50. |

`ORD-EDGE-75` ($75.00, exactly the limit) is not in a persona; the experiment cases use it.

## UI checklist (about 15 minutes)

Do this after `first_trace.py` and `simulate_traffic.py`.

1. Open project `support-agent`. One row per turn, not per session.
2. Open a trace. Confirm the tree is AGENT → CHAIN attempt → LLM → TOOL (a `gemini.retry.backoff` CHAIN span sits beside the attempts after a retryable failure), and that the LLM span has token counts.
3. Switch to Sessions. Open a `long_session-*` row and confirm five traces share one session.
4. Filter `attributes.tool.name = lookup_order` and status `ERROR`. `ORD-ERR-9` should be in that set.
5. Search `ORD-FAKE-0000`. The tool output should say `not_found`.
6. Open the dashboard **Support Agent Overview** (created by the observe script).
7. Run `--mode bad-day`, then re-run the observe script. The tool error-rate monitor threshold is 20%. The agent p95 latency monitor threshold is 2000 ms: turns have measured from under 1 to about 9 seconds depending on Gemini, so ordinary traffic can trip it. Raise it if you only want `ORD-SLOW-9` style problems to alert.

Monitors look back 24 hours (`WINDOW_SECONDS` in the script). They are evaluated about every 3 hours, so a 1 hour window usually missed your traffic and showed NO_DATA. The script moves existing monitors to the new window by name. New monitors also skip `scenario = experiment` traffic. Status can take up to 3 hours to change.

For a guided walk through every feature, see [docs/arize-tour.md](docs/arize-tour.md).

## Live commands in order

Run from the repo root with Doppler. The Gemini column counts calls on the free tier (15 per minute, 500 per day, shared with the judges).

| # | Command | Writes to Arize | Gemini calls |
| --- | --- | --- | --- |
| 1 | `uv run pytest` (offline, no Doppler needed) | no | 0 |
| 2 | `uv run python observe/setup_observability.py --dry-run`, then without the flag | monitor window updates | 0 |
| 3 | `uv run python observe/push_prompt.py` | prompt and label | 0 |
| 4 | `uv run python observe/setup_evals.py --dry-run`, then without `--dry-run` | 4 evaluators, 3 tasks | 0 |
| 5 | `ARIZE_PROMPT_LABEL=production uv run python chat.py -m "Where is order ORD-1001?"` | 1 trace | 2 (3 more if judges run) |
| 6 | `uv run python experiments/run_experiment.py --prompt baseline --limit 2` | dataset, 2 traces, experiment | about 5 |
| 7 | `uv run python experiments/run_experiment.py --prompt baseline`, then `--prompt candidate` | 2 experiments, 22 traces | about 30 each |
| 8 | `uv run python simulate_traffic.py` | about 10 traces | about 20, plus about 3 judge calls and, until step 4 is patched, 1 toxicity call per LLM span |

Wait 30 seconds after any traffic before looking in Arize. Always run `--dry-run` first on the setup scripts.
