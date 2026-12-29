"""Tool functions. Decorators emit TOOL spans the Gemini instrumentor cannot see."""

from __future__ import annotations

import json

from opentelemetry import trace

from tracing_setup import get_tracer

from agent.catalog import (
    escalate_to_support_record,
    issue_refund_record,
    lookup_order_record,
    search_kb_record,
)

tracer = get_tracer()


def _error_percent(value: float) -> None:
    """0 or 100 so a tracing monitor can average tool failures as a percent."""
    trace.get_current_span().set_attribute("tool.error_percent", value)


def _run(fn, *args):
    try:
        result = fn(*args)
    except Exception as exc:
        _error_percent(100.0)
        # @tracer.tool only writes output.value when the function returns.
        # A raised timeout otherwise leaves that field empty in Arize.
        payload = json.dumps({"status": "error", "message": str(exc)})
        span = trace.get_current_span()
        span.set_attribute("output.value", payload)
        span.set_attribute("output.mime_type", "application/json")
        raise
    _error_percent(0.0)
    return result


@tracer.tool
def lookup_order(order_id: str) -> str:
    """Look up an order by id. Returns status, items, and total in USD."""
    return _run(lookup_order_record, order_id)


@tracer.tool
def issue_refund(order_id: str, reason: str) -> str:
    """Refund an order when its total is at or under 75 USD. Requires a real order id."""
    return _run(issue_refund_record, order_id, reason)


@tracer.tool
def search_kb(query: str) -> str:
    """Search the help center for shipping, refunds, damaged items, and missing packages."""
    return _run(search_kb_record, query)


@tracer.tool
def escalate_to_support(order_id: str, reason: str) -> str:
    """Open a support ticket for a human specialist. Use for refunds over 75 USD, missing packages over 75 USD, and order service errors."""
    return _run(escalate_to_support_record, order_id, reason)


TOOLS = {
    "lookup_order": lookup_order,
    "issue_refund": issue_refund,
    "search_kb": search_kb,
    "escalate_to_support": escalate_to_support,
}
