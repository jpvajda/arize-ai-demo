# arize-ai-demo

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
```

Or for Doppler use:

`doppler run -- uv run python first_trace.py`

| Command | What it does |
| --- | --- |
| `first_trace.py` | One Gemini call. Confirms the project `support-agent` exists. |
| `simulate_traffic.py` | 6 sessions, one per persona. |
| `--count 30` | About 30 sessions, cycling the same personas. |
| `--mode bad-day` | Only the slow tool and the failing tool, so latency and error rate move. |
| `observe/setup_observability.py` | Dashboard from the tracing template, two custom metrics, two monitors, then a manual trigger. |

Gemini calls are paced 4.5 seconds apart so a multi-session run stays under the free-tier limit of 15 requests per minute for `gemini-3.5-flash-lite`. A per-minute limit waits and retries. A per-day limit stops. The daily cap is 500 requests and resets at midnight Pacific.

After `first_trace.py`, wait about 30 seconds, then open **Tracing Projects**. The row is named `support-agent` (`PROJECT_NAME` in `config.py`). If the project is missing, the observe script exits and tells you to send a trace first. Set `ARIZE_DEBUG=1` to print spans locally and export them one by one (use this when nothing arrives).

Offline check, no keys and no network:

```bash
uv run python tests/test_span_shape.py
```

## What the trace looks like

Each turn is an `AGENT` span. Gemini calls under that span are `LLM` spans (auto-instrumented). Each tool execution is a `TOOL` span with `tool.name`, `tool.description`, `tool.parameters`, input, and output.

`session.id` and `user.id` are set with `using_attributes` for every turn in the session. Arize groups those traces in the Sessions view.

| Persona | Order | What you should see |
| --- | --- | --- |
| `happy_path` | `ORD-1001` | Delivered, $42. Tool span status OK. |
| `slow_tool` | `ORD-SLOW-9` | Tool sleeps 3 seconds. Agent latency jumps. |
| `tool_error` | `ORD-ERR-9` | Tool span status ERROR (`upstream order service timeout`). |
| `over_limit` | `ORD-HIGH-9` | Refund denied. Order total is $240, limit is $75. Span stays OK. |
| `hallucinated_order` | `ORD-FAKE-0000` | `not_found`. The agent is told not to invent a refund. |
| `long_session` | `ORD-1002` | Five turns, one session, refund of $18.50. |

## UI checklist (about 15 minutes)

Do this after `first_trace.py` and `simulate_traffic.py`.

1. Open project `support-agent`. One row per turn, not per session.
2. Open a trace. Confirm the tree is AGENT → LLM → TOOL, and that the LLM span has token counts.
3. Switch to Sessions. Open a `long_session-*` row and confirm five traces share one session.
4. Filter `attributes.tool.name = lookup_order` and status `ERROR`. `ORD-ERR-9` should be in that set.
5. Search `ORD-FAKE-0000`. The tool output should say `not_found`.
6. Open the dashboard **Support Agent Overview** (created by the observe script).
7. Run `--mode bad-day`, wait about a minute, re-run the observe script. The tool error-rate monitor threshold is 20%. The agent p95 latency monitor threshold is 2000 ms. The script prints `isTriggered`.
