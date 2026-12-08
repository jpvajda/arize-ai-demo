"""Create the support-agent dashboard, custom metrics, and two monitors.

Run this after traces exist. The project is created on first export, so
`first_trace.py` or `simulate_traffic.py` has to succeed before this script
can find the model.

US GraphQL host is the default. Override with ARIZE_GRAPHQL_URL.
"""

from __future__ import annotations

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
GRAPHQL_URL = os.environ.get("ARIZE_GRAPHQL_URL", "https://app.arize.com/graphql").strip()
DASHBOARD_NAME = "Support Agent Overview"
ERROR_METRIC = "Tool span error rate"
LATENCY_METRIC = "Agent span p95 latency ms"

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
                "evaluationWindowLengthSeconds": 3600,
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


def rest(method: str, path: str, body: dict | None = None) -> tuple[int, dict]:
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(
        "https://api.arize.com" + path,
        data=data,
        method=method,
        headers={
            "Authorization": f"Bearer {_api_key()}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            raw = response.read().decode()
            return response.status, json.loads(raw) if raw else {}
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode(errors="replace")
        try:
            payload = json.loads(detail)
        except json.JSONDecodeError:
            payload = {"detail": detail[:500]}
        return exc.code, payload


def _rest_named(path: str, name: str) -> dict | None:
    status, payload = rest("GET", path)
    if status != 200:
        raise SystemExit(f"REST {path} failed HTTP {status}: {payload}")
    key = "dashboards" if "dashboards" in payload else "monitors"
    return next((item for item in payload.get(key, []) if item.get("name") == name), None)


def ensure_dashboard_rest(space_id: str) -> None:
    found = _rest_named(
        f"/v2/dashboards?space_id={space_id}&name={urllib.parse.quote(DASHBOARD_NAME)}&limit=20",
        DASHBOARD_NAME,
    )
    if found:
        print(f"dashboard exists: {found['name']}")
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
        "evaluation_window_length_seconds": 3600,
        "filters": filters,
        "notifications_enabled": False,
    }


def _span_filter(name: str, value: str) -> dict:
    return {
        "dimension": {"category": "SPAN_ATTRIBUTE", "name": name},
        "operator": "EQUALS",
        "values": [value],
    }


def ensure_monitor_rest(project_id: str, body: dict) -> str:
    found = _rest_named(
        f"/v2/monitors?project_id={project_id}&name={urllib.parse.quote(body['name'])}&limit=20",
        body["name"],
    )
    if found:
        print(f"monitor exists: {found['name']}")
        return found["id"]
    status, created = rest("POST", "/v2/monitors", body)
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


def setup_via_rest(model_id: str, space_id: str) -> None:
    """Free accounts cannot run GraphQL mutations. REST tracing monitors can."""
    print("GraphQL mutations are enterprise-only. Using the REST API.")
    ensure_dashboard_rest(space_id)
    kind = "attributes.openinference.span.kind"
    # GraphQL custom metrics are enterprise-only. tool.error_percent is 0 or 100
    # on each TOOL span, so AVG is the error rate and the threshold stays 20.
    error_id = None
    error_errors: list[str] = []
    for dimension in ("attributes.tool.error_percent", "tool.error_percent"):
        attempt = _tracing_monitor(
            model_id,
            ERROR_METRIC,
            "AVG",
            dimension,
            20.0,
            [_span_filter(kind, "TOOL")],
        )
        try:
            error_id = ensure_monitor_rest(model_id, attempt)
            break
        except RuntimeError as exc:
            error_errors.append(str(exc))
    if error_id is None:
        raise SystemExit("error monitor create failed: " + " | ".join(error_errors))
    latency_id = None
    latency_errors: list[str] = []
    for dimension in ("latency_ms", "attributes.latency_ms"):
        attempt = _tracing_monitor(
            model_id,
            LATENCY_METRIC,
            "P95",
            dimension,
            2000.0,
            [_span_filter(kind, "AGENT")],
        )
        try:
            latency_id = ensure_monitor_rest(model_id, attempt)
            break
        except RuntimeError as exc:
            latency_errors.append(str(exc))
    if latency_id is None:
        raise SystemExit("latency monitor create failed: " + " | ".join(latency_errors))
    for monitor_id in (error_id, latency_id):
        print_monitor_state(monitor_id)


def main() -> None:
    model, dashboard, space = find_project()
    print(f"project: {model['name']}")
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
        error_monitor = ensure_monitor(model["id"], monitors, ERROR_METRIC, error_id, 20.0)
        latency_monitor = ensure_monitor(
            model["id"], monitors, LATENCY_METRIC, latency_id, 2000.0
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
