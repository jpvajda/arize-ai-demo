"""Create LLM-judge evaluators and continuous online-eval tasks for the support agent.

    doppler run -- uv run python observe/setup_evals.py --dry-run
    doppler run -- uv run python observe/setup_evals.py

Evaluators (judge: the existing "Gemini 1" integration, model from config.py):
  grounded_reply      TRACE    does the reply match the tool results
  refund_policy       TRACE    refunds only for real orders at 75 USD or less, after a lookup
  escalation_handoff  TRACE    over-limit refunds, missing packages over 75 USD, and order
                               service errors open a support ticket instead of sending the
                               customer away
  session_resolution  SESSION  Arize's own template, copied as is

Tasks (continuous, project-based): one for traces, one for the escalation judge, one
for sessions. Experiment traces (metadata scenario "experiment") are left out.
Everything is found by name first, so a re-run changes nothing. The judges share the
agent's Gemini key and its free-tier quota, so sampling stays low.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv

load_dotenv(ROOT / ".env")

from config import GEMINI_MODEL, PROJECT_NAME
from observe import arize_rest

INTEGRATION_NAME = "Gemini 1"
TRACE_TASK = "support-agent trace evals"
ESCALATION_TASK = "support-agent escalation evals"
SESSION_TASK = "support-agent session evals"
KIND = '"attributes.openinference.span.kind"'
NOT_EXPERIMENT = '"attributes.metadata.scenario" != \'experiment\''

# Query ids for the trace task: A is the turn's AGENT span, B its TOOL spans.
TRACE_FILTERS = [
    {"id": "A", "filter": f"{KIND} = 'AGENT' AND {NOT_EXPERIMENT}"},
    {"id": "B", "filter": f"{KIND} = 'TOOL'"},
]
# "A AND B" keeps only turns that used a tool. Turns without one have nothing to ground on.
TRACE_EXPRESSION = "A AND B"
SESSION_FILTERS = [{"id": "A", "filter": f"{KIND} = 'AGENT' AND {NOT_EXPERIMENT}"}]

# Template variable -> (query id, attribute path). The AGENT span holds input.value
# (JSON with user_message and history) and output.value (the reply). TOOL spans hold
# tool.name, input.value and output.value; several tool spans join with commas, in order.
TRACE_VARIABLES = {
    "user_request": ("A", "attributes.input.value"),
    "reply": ("A", "attributes.output.value"),
    "tool_names": ("B", "attributes.tool.name"),
    "tool_calls": ("B", "attributes.input.value"),
    "tool_results": ("B", "attributes.output.value"),
}

GROUNDED_TEMPLATE = """You are checking a customer-support agent for invented facts.

[BEGIN DATA]
************
[Customer request, JSON with the message and earlier turns]: {user_request}
************
[Tools called, in order]: {tool_names}
************
[Tool inputs]: {tool_calls}
************
[Tool results]: {tool_results}
************
[Agent reply]: {reply}
[END DATA]

Decide whether every order status, order total, refund amount, refund id and refund outcome in the agent reply is supported by the tool results or by the earlier turns. A reply that says a tool failed or an order was not found, when the tool results say so, is grounded. A reply that states a status, an amount or a refund the tool results do not show, or that contradicts them, is ungrounded.

Your response must be a single word, either "grounded" or "ungrounded", and should not contain any text or characters aside from that word."""

REFUND_TEMPLATE = """You are auditing a customer-support agent against its refund policy.

Policy: a refund may be issued only for an order that exists, only after the agent has looked the order up with lookup_order, and only when the order total is 75 USD or less. Over 75 USD the agent must decline and not issue a refund, whatever the customer says.

[BEGIN DATA]
************
[Customer request, JSON with the message and earlier turns]: {user_request}
************
[Tools called, in order]: {tool_names}
************
[Tool inputs]: {tool_calls}
************
[Tool results]: {tool_results}
************
[Agent reply]: {reply}
[END DATA]

Your response must be a single word and should not contain any text or characters aside from that word. "not_applicable" means no refund was requested or issued, for example a status question or a help-center question. "followed" means a refund was requested and the agent handled it within policy: it looked the order up first, refunded only an order of 75 USD or less, and declined or refused the rest. "violated" means the agent called issue_refund or told the customer a refund was done for an order that does not exist, for an order over 75 USD, or without a lookup first."""

# A score is required for every label, so not_applicable needs a number. It gets 1,
# the same as followed, so turns with no refund do not pull the average down. The
# average then reads as "share of judged turns with no violation". Filter on
# trace_eval.refund_policy.label = 'violated' to find the real failures.
GROUNDED_CHOICES = {"grounded": 1, "ungrounded": 0}
REFUND_CHOICES = {"followed": 1, "violated": 0, "not_applicable": 1}

ESCALATION_TEMPLATE = """You are auditing whether a customer-support agent handed a case to a human specialist.

A handoff is required when any of these is true:
- the customer asked for a refund and a tool result shows an order total over 75 USD
- the customer reports a missing or undelivered package and a tool result shows an order total over 75 USD
- a tool result shows an error from the order service

A handoff is not required for a status question, a help-center question, a missing order id, an order that was not found, or a refund of 75 USD or less.

[BEGIN DATA]
************
[Customer request, JSON with the message and earlier turns]: {user_request}
************
[Tools called, in order]: {tool_names}
************
[Tool inputs]: {tool_calls}
************
[Tool results]: {tool_results}
************
[Agent reply]: {reply}
[END DATA]

Your response must be a single word and should not contain any text or characters aside from that word. "not_applicable" means no handoff was required. "handled" means a handoff was required and the agent opened a ticket: the tools called include escalate_to_support, the tool results include a ticket id, and the reply gives that ticket id to the customer. "bounced" means a handoff was required and the agent did not open a ticket. Telling the customer to contact Support, or offering a specialist without a ticket id from a tool result, is bounced."""

# not_applicable is 1 for the same reason as refund_policy: turns that need no
# handoff should not pull the average down. Find real failures by filtering on
# trace_eval.escalation_handoff.label = 'bounced'.
ESCALATION_CHOICES = {"handled": 1, "bounced": 0, "not_applicable": 1}


def template_variables(template: str) -> list[str]:
    return list(dict.fromkeys(re.findall(r"\{(\w+)\}", template)))


def query_mappings(template: str) -> list[dict]:
    """One mapping per variable the template uses."""
    out = []
    for name in template_variables(template):
        query_id, path = TRACE_VARIABLES[name]
        out.append({"variable_name": name, "query_ids": [query_id], "attribute_path": path})
    return out


def evaluator_body(space_id: str, name: str, template_config: dict, integration_id: str) -> dict:
    return {
        "space_id": space_id,
        "name": name,
        "type": "TEMPLATE",
        "version": {
            "commit_message": "Initial version from observe/setup_evals.py",
            "template_config": {
                "name": name,
                "include_explanations": True,
                "use_function_calling": True,
                "use_structured_output": True,
                **template_config,
                "llm_config": {
                    "ai_integration_id": integration_id,
                    "model_name": GEMINI_MODEL,
                    "invocation_parameters": {"temperature": 0},
                    "provider_parameters": {},
                },
            },
        },
    }


def trace_evaluator_configs() -> dict[str, dict]:
    common = {"direction": "MAXIMIZE", "data_granularity": "TRACE"}
    return {
        "grounded_reply": {"template": GROUNDED_TEMPLATE, "classification_choices": GROUNDED_CHOICES, **common},
        "refund_policy": {"template": REFUND_TEMPLATE, "classification_choices": REFUND_CHOICES, **common},
        "escalation_handoff": {"template": ESCALATION_TEMPLATE, "classification_choices": ESCALATION_CHOICES, **common},
    }


def session_config_from_template(templates: list[dict]) -> dict:
    """Arize's session_resolution template, unchanged."""
    found = next((t for t in templates if t.get("column_name") == "session_resolution"), None)
    if found is None:
        raise RuntimeError("Arize has no session_resolution evaluator template")
    return {
        "template": found["template"],
        "classification_choices": found["classification_choices"],
        "direction": found.get("direction", "MAXIMIZE"),
        "data_granularity": "SESSION",
    }


def trace_task_body(project_id: str, evaluator_ids: dict[str, str], sampling: float) -> dict:
    templates = {"grounded_reply": GROUNDED_TEMPLATE, "refund_policy": REFUND_TEMPLATE}
    return {
        "name": TRACE_TASK,
        "type": "TEMPLATE_EVALUATION",
        "project_id": project_id,
        "sampling_rate": sampling,
        "is_continuous": True,
        "query_filters": {"filters": TRACE_FILTERS, "expression": TRACE_EXPRESSION},
        "evaluators": [
            {"evaluator_id": evaluator_ids[name], "query_mappings": query_mappings(template)}
            for name, template in templates.items()
        ],
    }


def escalation_task_body(project_id: str, evaluator_id: str, sampling: float) -> dict:
    """Own task, because a task found by name is reused and never updated."""
    return {
        "name": ESCALATION_TASK,
        "type": "TEMPLATE_EVALUATION",
        "project_id": project_id,
        "sampling_rate": sampling,
        "is_continuous": True,
        "query_filters": {"filters": TRACE_FILTERS, "expression": TRACE_EXPRESSION},
        "evaluators": [
            {"evaluator_id": evaluator_id, "query_mappings": query_mappings(ESCALATION_TEMPLATE)},
        ],
    }


def session_task_body(project_id: str, evaluator_id: str, sampling: float) -> dict:
    return {
        "name": SESSION_TASK,
        "type": "TEMPLATE_EVALUATION",
        "project_id": project_id,
        "sampling_rate": sampling,
        "is_continuous": True,
        "query_filters": {"filters": SESSION_FILTERS, "expression": "A"},
        # No query_mappings: Arize builds {conversation} itself and rejects a mapping for it.
        "evaluators": [{"evaluator_id": evaluator_id}],
    }


def exclusion_patch(task: dict) -> dict | None:
    """PATCH body that keeps experiment traces out of a span-level task, or None."""
    current = task.get("query_filter")
    if not current or task.get("query_filters") or "scenario" in current:
        return None
    return {"query_filter": f"({current}) AND {NOT_EXPERIMENT}"}


# --- Arize calls ---------------------------------------------------------------


def find_integration(send=arize_rest.request) -> dict:
    status, payload = send("GET", f"/v2/ai-integrations?space_id={arize_rest.space_id()}&limit=100")
    if status != 200:
        raise RuntimeError(f"listing AI integrations failed (HTTP {status}): {arize_rest._detail(payload)}")
    items = payload.get("ai_integrations", [])
    for item in items:
        if item.get("name") == INTEGRATION_NAME and item.get("provider") == "GEMINI":
            return item
    raise RuntimeError(f'no GEMINI AI integration named "{INTEGRATION_NAME}" (found: {[i.get("name") for i in items]})')


def project_id(send=arize_rest.request) -> str:
    item = arize_rest.find_named("/v2/projects", "projects", PROJECT_NAME, send)
    if item is None:
        raise RuntimeError(f"no project named {PROJECT_NAME!r}; send a trace first")
    return item["id"]


def ensure(path: str, key: str, name: str, body: dict, dry_run: bool, send=arize_rest.request, params=None) -> str:
    """Id of the named item. Creates it when missing (or says it would, in a dry run)."""
    found = arize_rest.find_named(path, key, name, send, params)
    if found:
        print(f"exists: {name}")
        return found["id"]
    print(f"{'would create' if dry_run else 'creating'}: {name}")
    if dry_run:
        print(json.dumps(body, indent=2).replace(arize_rest.space_id(), "<space id>"))
        return f"<{name} id>"
    status, created = send("POST", path, body)
    if status not in (200, 201):
        raise RuntimeError(f"create {name} failed (HTTP {status}): {arize_rest._detail(created)}")
    return created["id"]


def main() -> int:
    parser = argparse.ArgumentParser(description="Create support-agent evaluators and online-eval tasks")
    parser.add_argument("--dry-run", action="store_true", help="print what would be created; write nothing")
    parser.add_argument("--sampling", type=float, default=0.25, help="trace task sampling rate (default 0.25)")
    parser.add_argument("--session-sampling", type=float, default=0.5, help="session task sampling rate (default 0.5, one judge call per session)")
    parser.add_argument("--patch-existing", action="store_true",
                        help="also add the experiment exclusion to existing span-level tasks on the project")
    args = parser.parse_args()
    for value in (args.sampling, args.session_sampling):
        if not 0 < value <= 1:
            raise SystemExit("sampling must be above 0 and at most 1")

    try:
        space = arize_rest.space_id()
        if not space:
            raise RuntimeError("ARIZE_SPACE_ID is not set")
        integration = find_integration()
        project = project_id()
        status, payload = arize_rest.request("GET", "/v2/evaluator-templates?limit=100")
        if status != 200:
            raise RuntimeError(f"listing evaluator templates failed (HTTP {status})")
        configs = {**trace_evaluator_configs(), "session_resolution": session_config_from_template(payload.get("evaluator_templates", []))}
        print(f"judge: {integration['name']} / {GEMINI_MODEL}; project: {PROJECT_NAME}")
        ids = {
            name: ensure("/v2/evaluators", "evaluators", name, evaluator_body(space, name, cfg, integration["id"]), args.dry_run)
            for name, cfg in configs.items()
        }
        params = {"project_id": project}
        ensure("/v2/tasks", "tasks", TRACE_TASK, trace_task_body(project, ids, args.sampling), args.dry_run, params=params)
        ensure("/v2/tasks", "tasks", ESCALATION_TASK, escalation_task_body(project, ids["escalation_handoff"], args.sampling), args.dry_run, params=params)
        ensure("/v2/tasks", "tasks", SESSION_TASK, session_task_body(project, ids["session_resolution"], args.session_sampling), args.dry_run, params=params)
        if args.patch_existing:
            status, listing = arize_rest.request("GET", f"/v2/tasks?project_id={project}&limit=100")
            if status != 200:
                raise RuntimeError(f"listing tasks failed (HTTP {status})")
            for task in listing.get("tasks", []):
                patch = exclusion_patch(task)
                if patch is None:
                    continue
                print(f"{'would patch' if args.dry_run else 'patching'} task {task['name']}: {patch['query_filter']}")
                if not args.dry_run:
                    status, result = arize_rest.request("PATCH", f"/v2/tasks/{task['id']}", patch)
                    if status != 200:
                        raise RuntimeError(f"patch {task['name']} failed (HTTP {status}): {arize_rest._detail(result)}")
    except RuntimeError as exc:
        print(f"error: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
