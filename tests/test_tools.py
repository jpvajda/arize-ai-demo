"""Tool functions: the TOOL spans they emit and how `_run_tool` calls them."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
from opentelemetry.trace import StatusCode

from agent import support_agent
from agent.tools import (
    TOOLS,
    escalate_to_support,
    issue_refund,
    lookup_order,
    search_kb,
)
from fakes import attrs as _attrs

TOOL_CALLS = [
    ("lookup_order", {"order_id": "ORD-1001"}),
    ("issue_refund", {"order_id": "ORD-1002", "reason": "damaged"}),
    ("search_kb", {"query": "refund window"}),
    ("escalate_to_support", {"order_id": "ORD-HIGH-9", "reason": "over limit"}),
]


def _call(name: str, **args):
    return SimpleNamespace(name=name, args=args)


def test_tool_error_sets_error_status(spans) -> None:
    with pytest.raises(RuntimeError):
        lookup_order("ORD-ERR-9")
    tool = spans.all()[-1]
    assert _attrs(tool)["openinference.span.kind"] == "TOOL"
    assert tool.status.status_code == StatusCode.ERROR
    assert "upstream order service timeout" in _attrs(tool)["output.value"]
    assert _attrs(tool)["output.mime_type"] == "application/json"


def test_escalate_opens_a_ticket_even_when_lookup_fails(spans) -> None:
    from agent.catalog import escalate_to_support_record

    first = json.loads(escalate_to_support("ORD-ERR-9", "order service timeout"))
    second = json.loads(escalate_to_support_record("ORD-ERR-9", "again"))
    missing = json.loads(escalate_to_support_record("ORD-FAKE-0000", "missing"))
    assert first == {
        "status": "escalated",
        "ticket_id": "ESC-ORD-ERR-9",
        "order_id": "ORD-ERR-9",
        "reason": "order service timeout",
    }
    assert second["ticket_id"] == "ESC-ORD-ERR-9"
    assert missing["status"] == "not_found"
    tool = spans.named("escalate_to_support")[-1]
    assert _attrs(tool)["openinference.span.kind"] == "TOOL"
    assert _attrs(tool)["tool.name"] == "escalate_to_support"
    assert tool.status.status_code == StatusCode.OK
    assert "ESC-ORD-ERR-9" in _attrs(tool)["output.value"]


def test_tools_map_holds_the_four_tools() -> None:
    assert TOOLS == {
        "lookup_order": lookup_order,
        "issue_refund": issue_refund,
        "search_kb": search_kb,
        "escalate_to_support": escalate_to_support,
    }


@pytest.mark.parametrize(("name", "args"), TOOL_CALLS)
def test_each_tool_emits_a_described_tool_span(spans, name, args) -> None:
    result = TOOLS[name](**args)

    tool = spans.one(name)
    found = _attrs(tool)
    assert found["openinference.span.kind"] == "TOOL"
    assert found["tool.name"] == name
    assert found["tool.description"] == TOOLS[name].__doc__
    parameters = json.loads(found["tool.parameters"])
    assert set(parameters["properties"]) == set(args)
    assert set(parameters["required"]) == set(args)
    assert json.loads(found["input.value"]) == args
    assert found["output.value"] == result
    assert found["tool.error_percent"] == 0.0
    assert tool.status.status_code == StatusCode.OK


@pytest.mark.parametrize(
    ("tool_fn", "args"),
    [(lookup_order, ("ORD-ERR-9",)), (issue_refund, ("ORD-ERR-9", "broken"))],
)
def test_failed_tool_reports_100_error_percent(spans, tool_fn, args) -> None:
    with pytest.raises(RuntimeError, match="upstream order service timeout"):
        tool_fn(*args)

    [tool] = spans.kind("TOOL")
    assert _attrs(tool)["tool.error_percent"] == 100.0
    assert tool.status.status_code == StatusCode.ERROR
    assert json.loads(_attrs(tool)["output.value"]) == {
        "status": "error",
        "message": "upstream order service timeout",
    }


def test_denied_refund_is_an_ok_span(spans) -> None:
    """A policy refusal is an answer, not a tool failure."""
    result = json.loads(issue_refund("ORD-HIGH-9", "does not fit"))

    assert result["status"] == "denied"
    tool = spans.one("issue_refund")
    assert tool.status.status_code == StatusCode.OK
    assert _attrs(tool)["tool.error_percent"] == 0.0


@pytest.fixture
def heard(monkeypatch):
    """(name, args, ok, status) for each call the tool listener received."""
    calls: list[tuple] = []
    monkeypatch.setattr(support_agent, "TOOL_LISTENER", lambda *item: calls.append(item))
    return calls


def test_run_tool_returns_the_result_and_tells_the_listener(spans, heard) -> None:
    result = support_agent._run_tool(_call("lookup_order", order_id="ORD-1001"))

    assert json.loads(result)["status"] == "ok"
    assert heard == [("lookup_order", {"order_id": "ORD-1001"}, True, "ok")]
    assert spans.one("lookup_order")


def test_run_tool_turns_a_tool_failure_into_error_json(spans, heard) -> None:
    result = support_agent._run_tool(_call("lookup_order", order_id="ORD-ERR-9"))

    assert json.loads(result) == {
        "status": "error",
        "message": "upstream order service timeout",
    }
    assert heard == [("lookup_order", {"order_id": "ORD-ERR-9"}, False, "error")]
    assert spans.one("lookup_order").status.status_code == StatusCode.ERROR


def test_run_tool_unknown_tool_returns_error_json(spans, heard) -> None:
    result = support_agent._run_tool(_call("delete_account", user="user-ava"))

    assert json.loads(result) == {
        "status": "error",
        "message": "unknown tool delete_account",
    }
    assert heard == [("delete_account", {"user": "user-ava"}, False, "error")]
    assert spans.all() == []
