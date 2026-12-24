"""Create the support-agent dashboard, custom metrics, and two monitors.

Run this after traces exist. The project is created on first export, so
`first_trace.py` or `simulate_traffic.py` has to succeed before this script
can find the model.

US GraphQL host is the default. Override with ARIZE_GRAPHQL_URL.

--dry-run reads from Arize and prints what the REST path would create or change.
It writes nothing and skips the GraphQL mutations.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
load_dotenv(ROOT / ".env")

from config import PROJECT_NAME
from observe.arize_rest import request as rest

GRAPHQL_URL = os.environ.get("ARIZE_GRAPHQL_URL", "https://app.arize.com/graphql").strip()
DASHBOARD_NAME = "Support Agent Overview"
ERROR_METRIC = "Tool span error rate"
LATENCY_METRIC = "Agent span p95 latency ms"
# Monitors are evaluated about every 3 hours (scheduled cadence 10800s). A 1 hour window
# misses most traffic between runs and shows NO_DATA, so look back a full day.
WINDOW_SECONDS = 86400
ERROR_THRESHOLD_PERCENT = 20.0
# The rate-limiter wait normally happens before the AGENT span opens. Turns measured on
# 2026-12-24 took about 0.5 to 5 s depending on Gemini, so a p95 of 2000 ms can trip on
# ordinary traffic. Raise it if you want only ORD-SLOW-9 style problems to alert.
LATENCY_THRESHOLD_MS = 2000.0
EXCLUDE_EXPERIMENTS = {
    "dimension": {"category": "SPAN_ATTRIBUTE", "name": "attributes.metadata.scenario"},
    "operator": "NOT_EQUALS",
    "values": ["experiment"],
}

ERROR_AQL = """
SELECT
    COUNT(*) FILTER (WHERE "status_code" = 'ERROR') /
    COUNT(*) * 100
FROM model
WHERE "attributes.openinference.span.kind" = 'TOOL'
""".strip()

LATENCY_AQL = """
SELECT APPROX_QUANTILE("latency_ms", quantile=0.95)
FROM model
WHERE "attributes.openinference.span.kind" = 'AGENT'
""".strip()

FIND_PROJECT = """
query FindProject($search: String!) {
  viewer {
    spaces(first: 20) {
      edges {
        node {
          id
          name
          models(search: $search, first: 10) {
            edges { node { id name } }
          }
          dashboards(search: "Support Agent Overview", first: 5) {
            edges { node { id name } }
          }
        }
      }
    }
  }
}
"""

LIST_METRICS_CONNECTION = """
query Metrics($id: ID!) {
  node(id: $id) {
    ... on Model {
      customMetrics(first: 50) {
        edges { node { id name } }
      }
      monitors(first: 50) {
        edges { node { id name } }
      }
    }
  }
}
"""

LIST_METRICS_LIST = """
query Metrics($id: ID!) {
  node(id: $id) {
    ... on Model {
      customMetrics { id name }
      monitors(first: 50) {
        edges { node { id name } }
      }
    }
  }
}
"""

CREATE_DASHBOARD = """
mutation CreateDashboard($input: CreateDashboardFromTemplateMutationInput!) {
  createDashboardFromTemplate(input: $input) {
    dashboard { id name }
  }
}
"""

CREATE_METRIC = """
mutation CreateMetric($input: CreateCustomMetricMutationInput!) {
  createCustomMetric(input: $input) {
    customMetric { id name }
  }
}
"""

CREATE_MONITOR = """
mutation CreateMonitor($input: CreatePerformanceMonitorMutationInput!) {
  createPerformanceMonitor(input: $input) {
    monitor { id name }
  }
}
"""

TRIGGER = """
mutation Trigger($id: ID!) {
  triggerMonitor(input: { monitorId: $id }) {
    success
    monitor { id name status isTriggered }
  }
}
"""


def _api_key() -> str:
    key = os.environ.get("ARIZE_API_KEY", "").strip()
    if not key:
        raise SystemExit(
            "Missing ARIZE_API_KEY. Set it in .env. Do not paste the value into chat."
        )
    return key


def graphql(query: str, variables: dict) -> dict:
    body = json.dumps({"query": query, "variables": variables}).encode()
    request = urllib.request.Request(
        GRAPHQL_URL,
        data=body,
        headers={
            "Content-Type": "application/json",
            "x-api-key": _api_key(),
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            payload = json.loads(response.read().decode())
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode(errors="replace")[:500]
        raise RuntimeError(f"GraphQL HTTP {exc.code} from {GRAPHQL_URL}: {detail}") from exc
    if payload.get("errors"):
        raise RuntimeError(json.dumps(payload["errors"], indent=2))
    return payload["data"]


def _edges(connection) -> list[dict]:
    if not connection:
        return []
    if isinstance(connection, list):
        return connection
    return [edge["node"] for edge in connection.get("edges", [])]


def find_project() -> tuple[dict, dict | None, dict]:
    data = graphql(FIND_PROJECT, {"search": PROJECT_NAME})
    spaces = _edges(data["viewer"]["spaces"])
    for space in spaces:
        for model in _edges(space["models"]):
            if model["name"] == PROJECT_NAME:
                dashboard = next(
                    (item for item in _edges(space["dashboards"]) if item["name"] == DASHBOARD_NAME),
                    None,
                )
                return model, dashboard, space
    names = [space["name"] for space in spaces]
    raise SystemExit(
        f"No project named {PROJECT_NAME!r} in spaces {names or '(none)'}. "
        "Send a trace first: uv run python first_trace.py"
    )


def list_metrics_and_monitors(model_id: str) -> tuple[list[dict], list[dict]]:
    try:
        node = graphql(LIST_METRICS_CONNECTION, {"id": model_id})["node"]
        return _edges(node["customMetrics"]), _edges(node["monitors"])
    except RuntimeError:
        node = graphql(LIST_METRICS_LIST, {"id": model_id})["node"]
        return _edges(node.get("customMetrics")), _edges(node["monitors"])


def ensure_metric(model_id: str, existing: list[dict], name: str, aql: str) -> str:
    found = next((item for item in existing if item["name"] == name), None)
    if found:
        print(f"metric exists: {name}")
        return found["id"]
    created = graphql(
        CREATE_METRIC,
        {
            "input": {
                "modelId": model_id,
                "name": name,
                "description": name,
                "metric": aql,
            }
        },
    )["createCustomMetric"]["customMetric"]
    print(f"metric created: {created['name']}")
    return created["id"]


def ensure_monitor(model_id: str, existing: list[dict], name: str, metric_id: str, threshold: float) -> str:
    found = next((item for item in existing if item["name"] == name), None)
    if found:
        print(f"monitor exists: {name}")
        return found["id"]
    created = graphql(
        CREATE_MONITOR,
        {
            "input": {
                "modelId": model_id,
                "name": name,
                "customMetricId": metric_id,
                "operator": "greaterThan",
                "threshold": threshold,
                "evaluationWindowLengthSeconds": WINDOW_SECONDS,
            }
        },
    )["createPerformanceMonitor"]["monitor"]
    print(f"monitor created: {created['name']}")
    return created["id"]


def _use_rest(exc: BaseException) -> bool:
    text = str(exc).lower()
    return any(
        token in text
        for token in ("enterprise", "unauthorized", "createcustommetric", "mutation", "graphql http")
    )


def _rest_named(path: str, name: str) -> dict | None:
    status, payload = rest("GET", path, timeout=60)
    if status != 200:
        raise SystemExit(f"REST {path} failed HTTP {status}: {payload}")
    key = "dashboards" if "dashboards" in payload else "monitors"
    return next((item for item in payload.get(key, []) if item.get("name") == name), None)


def ensure_dashboard_rest(space_id: str, dry_run: bool = False) -> None:
    found = _rest_named(
        f"/v2/dashboards?space_id={space_id}&name={urllib.parse.quote(DASHBOARD_NAME)}&limit=20",
        DASHBOARD_NAME,
    )
    if found:
        print(f"dashboard exists: {found['name']}")
        return
    if dry_run:
        print(f"would create dashboard: {DASHBOARD_NAME}")
        return
    status, created = rest(
        "POST",
        "/v2/dashboards",
        {"space_id": space_id, "name": DASHBOARD_NAME},
    )
    if status not in (200, 201):
        raise SystemExit(f"dashboard create failed HTTP {status}: {created}")
    print(f"dashboard created: {created['name']}")


def _tracing_monitor(project_id: str, name: str, metric: str, dimension: str, threshold: float, filters: list[dict]) -> dict:
    return {
        "type": "TRACING",
        "project_id": project_id,
        "name": name,
        "metric": metric,
        "dimension": {"category": "SPAN_ATTRIBUTE", "name": dimension},
        "threshold": {"type": "MANUAL_SINGLE", "operator": "GREATER_THAN", "value": threshold},
        "evaluation_window_length_seconds": WINDOW_SECONDS,
        "filters": filters,
        "notifications_enabled": False,
    }


def _span_filter(name: str, value: str) -> dict:
    return {
        "dimension": {"category": "SPAN_ATTRIBUTE", "name": name},
        "operator": "EQUALS",
        "values": [value],
    }


def ensure_monitor_rest(project_id: str, body: dict, dry_run: bool = False) -> str:
    """Create the monitor, or bring an existing one (found by name) to the current window."""
    found = _rest_named(
        f"/v2/monitors?project_id={project_id}&name={urllib.parse.quote(body['name'])}&limit=20",
        body["name"],
    )
    if found:
        current = found.get("evaluation_window_length_seconds")
        if current == WINDOW_SECONDS:
            print(f"monitor exists: {found['name']} (window {current}s)")
            return found["id"]
        print(f"monitor {found['name']}: window {current}s -> {WINDOW_SECONDS}s" + (" (dry run)" if dry_run else ""))
        if not dry_run:
            status, updated = rest(
                "PATCH",
                f"/v2/monitors/{urllib.parse.quote(found['id'], safe='')}",
                {"evaluation_window_length_seconds": WINDOW_SECONDS},
                timeout=60,
            )
            if status != 200:
                raise SystemExit(f"monitor update failed HTTP {status}: {updated}")
        return found["id"]
    if dry_run:
        print(f"would create monitor: {body['name']}")
        print(json.dumps(body, indent=2))
        return "<monitor id>"
    status, created = rest("POST", "/v2/monitors", body, timeout=60)
    if status not in (200, 201):
        raise RuntimeError(f"HTTP {status}: {json.dumps(created)}")
    print(f"monitor created: {created['name']}")
    return created["id"]


def print_monitor_state(monitor_id: str) -> None:
    status, payload = rest("GET", f"/v2/monitors/{urllib.parse.quote(monitor_id)}")
    if status != 200:
        print(f"trigger failed for {monitor_id}: HTTP {status} {payload}")
        print("Spans can take about a minute to become queryable. Re-run this script.")
        return
    state = payload.get("status")
    print(
        f"triggered {payload.get('name')}: "
        f"status={state} "
        f"isTriggered={state == 'TRIGGERED'} "
        f"value={payload.get('latest_computed_value')}"
    )


def _create_first_working(project_id, name, metric, dimensions, threshold, kind_value, dry_run) -> str:
    """Try each dimension spelling, first with the experiment exclusion, then without."""
    kind = "attributes.openinference.span.kind"
    errors: list[str] = []
    for dimension in dimensions:
        for exclude in (True, False):
            filters = [_span_filter(kind, kind_value)] + ([EXCLUDE_EXPERIMENTS] if exclude else [])
            body = _tracing_monitor(project_id, name, metric, dimension, threshold, filters)
            try:
                return ensure_monitor_rest(project_id, body, dry_run)
            except RuntimeError as exc:
                errors.append(str(exc))
    raise SystemExit(f"{name} monitor create failed: " + " | ".join(errors))


def setup_via_rest(model_id: str, space_id: str, dry_run: bool = False) -> None:
    """Free accounts cannot run GraphQL mutations. REST tracing monitors can."""
    print("GraphQL mutations are enterprise-only. Using the REST API.")
    ensure_dashboard_rest(space_id, dry_run)
    # GraphQL custom metrics are enterprise-only. tool.error_percent is 0 or 100
    # on each TOOL span, so AVG is the error rate and the threshold stays 20.
    error_id = _create_first_working(
        model_id, ERROR_METRIC, "AVG",
        ("attributes.tool.error_percent", "tool.error_percent"),
        ERROR_THRESHOLD_PERCENT, "TOOL", dry_run,
    )
    latency_id = _create_first_working(
        model_id, LATENCY_METRIC, "P95", ("latency_ms", "attributes.latency_ms"),
        LATENCY_THRESHOLD_MS, "AGENT", dry_run,
    )
    if dry_run:
        return
    for monitor_id in (error_id, latency_id):
        print_monitor_state(monitor_id)


def main() -> None:
    parser = argparse.ArgumentParser(description="Create the support-agent dashboard and monitors")
    parser.add_argument("--dry-run", action="store_true", help="read only: show what the REST path would create or change")
    args = parser.parse_args()
    model, dashboard, space = find_project()
    print(f"project: {model['name']}")
    if args.dry_run:
        setup_via_rest(model["id"], space["id"], dry_run=True)
        return
    try:
        if dashboard is None:
            created = graphql(
                CREATE_DASHBOARD,
                {
                    "input": {
                        "name": DASHBOARD_NAME,
                        "modelId": model["id"],
                        "template": "generativeLlmModelV2",
                    }
                },
            )["createDashboardFromTemplate"]["dashboard"]
            print(f"dashboard created: {created['name']}")
        else:
            print(f"dashboard exists: {dashboard['name']}")

        metrics, monitors = list_metrics_and_monitors(model["id"])
        error_id = ensure_metric(model["id"], metrics, ERROR_METRIC, ERROR_AQL)
        latency_id = ensure_metric(model["id"], metrics, LATENCY_METRIC, LATENCY_AQL)
        metrics, monitors = list_metrics_and_monitors(model["id"])
        error_monitor = ensure_monitor(model["id"], monitors, ERROR_METRIC, error_id, ERROR_THRESHOLD_PERCENT)
        latency_monitor = ensure_monitor(
            model["id"], monitors, LATENCY_METRIC, latency_id, LATENCY_THRESHOLD_MS
        )
        for monitor_id in (error_monitor, latency_monitor):
            try:
                result = graphql(TRIGGER, {"id": monitor_id})["triggerMonitor"]
                print(
                    f"triggered {result['monitor']['name']}: "
                    f"status={result['monitor']['status']} "
                    f"isTriggered={result['monitor']['isTriggered']}"
                )
            except RuntimeError as exc:
                if _use_rest(exc):
                    raise
                print(f"trigger failed for {monitor_id}: {exc}")
                print("Spans can take about a minute to become queryable. Re-run this script.")
    except RuntimeError as exc:
        if not _use_rest(exc):
            raise
        setup_via_rest(model["id"], space["id"])


if __name__ == "__main__":
    main()
