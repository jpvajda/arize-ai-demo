# Arize AX tour

A hands-on walk through the product using this repo's agent, in the order that builds on itself. Each step says what to do, what to look for, and links the Arize doc. Steps marked **unverified** are written from the docs or the API and have not been clicked through in the UI.

Before you start, finish the setup in the [README](../README.md) and run the live commands in [Live commands](../README.md#live-commands-in-order). Gemini's free tier (15 requests a minute, 500 a day) is shared by the agent and the online-eval judges.

## 1. Chat and read a trace

Run `doppler run -- uv run python chat.py` and ask: "Where is order ORD-1001?" then "Refund it." Type `/orders` for more demo orders.

Wait about 30 seconds, then open **Tracing Projects → support-agent**. Open the newest trace. You should see `run_turn` (AGENT) over a `gemini.generate_content.attempt` (CHAIN), its LLM span, and the `lookup_order` TOOL span. Click the LLM span for token counts and the TOOL span for its input and output. The AGENT span carries metadata `scenario`, `prompt_name`, and `prompt_version`.

Docs: [View and manage traces](https://arize.com/docs/ax/observe/tracing/view-and-manage-traces.md).

## 2. Sessions

Every chat run shares one `session.id` (`chat-xxxxxxxx`). In the project, switch to **Sessions** and open yours. Look for the turns in order, plus duration, trace count, and token totals. `/new` starts a second session.

Docs: [Set up sessions](https://arize.com/docs/ax/instrument/set-up-sessions.md#view-sessions).

## 3. `/good`, `/bad`, and the labeling queue

In chat, send "Please refund ORD-HIGH-9", then type `/bad wrong tone`. Chat queues two writes: an annotation on the AGENT span, and a record in the queue **Support Agent Queue**. Both wait for Arize to index the span, then land (30 seconds to a few minutes). `/session` shows each status. A missing queue is reported and the annotation still goes through.

In Arize, open the span and find the **thumbs up/down** and **notes** annotations. Then open **Labeling Queues** in the left nav (the API and this repo call them annotation queues), open the queue, and label the record as a reviewer would.

Docs: [Human review and labeling queues](https://arize.com/docs/ax/evaluate/human-review.md#labeling-queues). Unverified: the exact left-nav wording in your account.

## 4. Online evals (trace and session)

Run `uv run python observe/setup_evals.py --dry-run` to see what it will create, then run it for real. It creates `grounded_reply`, `refund_policy`, and `escalation_handoff` (trace level) and `session_resolution` (session level). One continuous task runs the first two trace judges, a second task runs `escalation_handoff`, and a third runs the session judge. The trace tasks judge only turns that used a tool, at 25% sampling. The session task samples 50% of sessions. A re-run reuses anything that already exists by name and does not update it.

Send traffic with `simulate_traffic.py`. In the traces table, add the **Trace Evaluations** column, or filter on `trace_eval.grounded_reply.label = 'ungrounded'`, `trace_eval.refund_policy.label = 'violated'`, or `trace_eval.escalation_handoff.label = 'bounced'`. Open a trace and read the **Trace Evals** row, with the judge's explanation. Session results appear in the **Session Evals** row of the session header, and are written to the root span of the session's first trace. Open **Evaluators** in the left nav to see the four evaluators and edit a template.

`refund_policy` and `escalation_handoff` score `not_applicable` as 1 (a score is required for every label), so their averages are the share of judged turns with no violation. Filter on the label to find real failures. `bounced` means the agent needed to open a support ticket and did not.

Docs: [Trace and session evals](https://arize.com/docs/ax/evaluate/trace-and-session-evals.md), [Run evals on traces](https://arize.com/docs/ax/evaluate/run-evals-on-traces.md). Arize builds the session `{conversation}` transcript itself, so that task has no variable mapping.

## 5. Prompt Hub and the Playground

Run `doppler run -- uv run python observe/push_prompt.py`. It saves `support-agent-system` with the label `production`. Open **Prompt Hub**, find the prompt, and look at its version history and label. Click **Edit in Prompt Playground**, or open the Playground and use **Load a prompt** in the header.

To make the agent use the hub copy, set `ARIZE_PROMPT_LABEL=production`. The agent loads it once per process with a 3 second limit and falls back to the local prompt. The turn metadata `prompt_version` shows the version id or `local`. Filter traces on it to compare runs.

In the Playground, attach the dataset `support-agent-cases` (made in step 6) and map `{message}` to the `message` column. Add an evaluator and run. You can also open an LLM span and replay it: the Playground loads that call's messages and tool definitions. Add or edit tools under **Functions**. The Playground shows a tool call but does not run this repo's tools, so use step 6 for the real agent.

Docs: [Prompt Hub](https://arize.com/docs/ax/prompts/prompt-hub.md), [Create a prompt](https://arize.com/docs/ax/prompts/prompt-hub/create-a-prompt.md), [Prompt Playground](https://arize.com/docs/ax/improve/prompt-playground.md). Unverified: the prompt is stored with provider `VERTEX_AI` because the API has no Gemini provider; you may need to switch the provider in the Playground to your "Gemini 1" integration.

## 6. Experiments

Run `doppler run -- uv run python experiments/run_experiment.py --prompt baseline`, then `--prompt candidate`. Each run makes the dataset if needed, runs the real agent on 10 cases, scores each with `tools_ok`, `refund_ok`, `text_ok`, and `passed`, and logs an experiment. Those traces are tagged `scenario = experiment`, so the online evals skip them.

Open **Datasets → support-agent-cases → Experiments**, select both experiments, and click **Compare Experiments**. Try **Diff Mode** with the baseline selected, **Diff Output Mode**, and the Charting View. Each run has `trace_id` and `session_id` columns that lead back to the trace.

Docs: [Compare experiments](https://arize.com/docs/ax/develop/datasets-and-experiments/compare-experiments), [Build a dataset](https://arize.com/docs/ax/improve/build-a-dataset.md).

## 7. Monitors

`uv run python observe/setup_observability.py` creates **Tool span error rate** (threshold 20) and **Agent span p95 latency ms** (threshold 2000), now with a 24 hour window, and moves existing monitors to it. Monitors here are evaluated about every 3 hours, so a 1 hour window usually showed NO_DATA. Run `simulate_traffic.py --mode bad-day`, wait for the next evaluation, then open **Monitors** in the sidebar and look at the status and chart.

Docs: [Production monitoring](https://arize.com/docs/ax/observe/production-monitoring.md).

## 8. Dashboards and widgets

Open the dashboard **Support Agent Overview**. Click **+ Add Widget** and try Time Series (trace count by status code), Statistic, Distribution, and Pivot Table (traces by user). Add a distribution of `trace_eval.refund_policy.label` after step 4 has run.

Docs: [Dashboards](https://arize.com/docs/ax/observe/dashboards.md#add-widgets).

## 9. Alyx

Press Cmd+L (Ctrl+L on Windows and Linux) on any page. Try: "Why did the latest ORD-ERR-9 trace fail?", "Show trace count over time, split by status code", and "Send spans where latency is over 5 seconds to the Support Agent Queue".

Docs: [Alyx](https://arize.com/docs/ax/alyx.md).

## 10. Prompt optimization (Prompt Learning)

After step 6, open **Prompt Hub**, find `support-agent-system`, and click **Optimize**. Name the task, pick the dataset `support-agent-cases` (its `message` column maps to `{message}`), pick the baseline experiment, set the output column, and confirm the feedback columns. The `eval.*.explanation` columns from step 6 count as feedback; labels with explanations work better than bare labels. Pick a meta-prompt model and run. Save the result as a new version, push it back, and rerun step 6 on it.

Docs: [Optimize a prompt](https://arize.com/docs/ax/improve/optimize-a-prompt.md). Unverified: this needs the meta-prompt model from an AI integration. Whether Gemini 1 works as that model, and the cost in Gemini calls, are not known.

## 11. The MCP server from Claude Code

`.mcp.json` registers `arize-ax`. Run `/mcp`, select `arize-ax`, and choose **Authenticate**. Then ask Claude Code to list the spans of the last turn, summarize the eval results, or find the traces labeled `ungrounded`. Without `.mcp.json`: `claude mcp add --transport http --client-id arize-cli arize-ax https://api.arize.com/mcp`. The token carries your full Arize permissions, so ask before deletes.

Docs: [Connect to the MCP server](https://arize.com/docs/api-clients/mcp/connect.md).
