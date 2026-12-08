"""Offline check that AGENT and TOOL spans carry OpenInference fields.

This does not call Arize or Gemini. It stubs the exporter and the model
so the span tree can be asserted without credentials.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

os.environ.setdefault("ARIZE_SPACE_ID", "local-test")
os.environ.setdefault("ARIZE_API_KEY", "local-test")
os.environ.setdefault("GEMINI_API_KEY", "local-test")

from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode

import arize.otel as arize_otel
import openinference.instrumentation.google_genai as genai_instr

EXPORTER = InMemorySpanExporter()
PROVIDER = TracerProvider()
PROVIDER.add_span_processor(SimpleSpanProcessor(EXPORTER))


def _fake_register(**kwargs):
    return PROVIDER


class _FakeInstrumentor:
    def instrument(self, tracer_provider=None):
        return None


arize_otel.register = _fake_register
genai_instr.GoogleGenAIInstrumentor = _FakeInstrumentor

from google.genai import types

import agent.support_agent as support_agent
from agent.tools import lookup_order


class _Models:
    def __init__(self):
        self.calls = 0

    def generate_content(self, model, contents, config):
        self.calls += 1
        if self.calls == 1:
            content = types.Content(
                role="model",
                parts=[
                    types.Part(
                        function_call=types.FunctionCall(
                            name="lookup_order",
                            args={"order_id": "ORD-1001"},
                        )
                    )
                ],
            )
            return SimpleNamespace(candidates=[SimpleNamespace(content=content)], text=None)
        content = types.Content(
            role="model",
            parts=[types.Part(text="Order ORD-1001 is delivered.")],
        )
        return SimpleNamespace(
            candidates=[SimpleNamespace(content=content)],
            text="Order ORD-1001 is delivered.",
        )


def _attrs(span) -> dict:
    return dict(span.attributes or {})


def test_turn_emits_agent_and_tool_spans() -> None:
    EXPORTER.clear()
    support_agent.MIN_INTERVAL_SECONDS = 0
    support_agent._client = SimpleNamespace(models=_Models())
    replies = support_agent.run_session(
        session_id="session-test",
        user_id="user-ava",
        turns=["Where is order ORD-1001?"],
        scenario="happy_path",
    )
    assert replies == ["Order ORD-1001 is delivered."]
    spans = EXPORTER.get_finished_spans()
    by_kind = {}
    for span in spans:
        kind = _attrs(span).get("openinference.span.kind")
        by_kind.setdefault(kind, []).append(span)

    assert "AGENT" in by_kind
    assert "TOOL" in by_kind
    agent = by_kind["AGENT"][0]
    tool = by_kind["TOOL"][0]
    assert _attrs(agent)["session.id"] == "session-test"
    assert _attrs(agent)["user.id"] == "user-ava"
    assert "ORD-1001" in _attrs(agent)["input.value"]
    assert _attrs(agent)["output.value"] == "Order ORD-1001 is delivered."
    assert agent.status.status_code == StatusCode.OK
    assert _attrs(tool)["tool.name"] == "lookup_order"
    assert _attrs(tool)["tool.description"]
    assert _attrs(tool)["tool.parameters"]
    assert "ORD-1001" in _attrs(tool)["output.value"]
    assert tool.status.status_code == StatusCode.OK
    assert tool.parent.span_id == agent.context.span_id


def test_tool_call_nests_under_the_llm_span() -> None:
    EXPORTER.clear()
    with support_agent.tracer.start_as_current_span(
        "GenerateContent",
        openinference_span_kind="llm",
    ) as llm:
        llm_id = llm.get_span_context().span_id
    call = SimpleNamespace(name="lookup_order", args={"order_id": "ORD-ERR-9"})
    reply = support_agent._run_tool(call)
    assert "upstream order service timeout" in reply
    spans = EXPORTER.get_finished_spans()
    tool = [span for span in spans if _attrs(span).get("openinference.span.kind") == "TOOL"][-1]
    assert tool.parent.span_id == llm_id
    assert tool.status.status_code == StatusCode.ERROR


def test_quota_wait_distinguishes_daily_cap() -> None:
    minute = {
        "error": {
            "details": [
                {"quotaId": "GenerateRequestsPerMinutePerProjectPerModel-FreeTier"},
                {"retryDelay": "22s"},
            ]
        }
    }
    daily = {"error": {"details": [{"quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier"}]}}
    assert support_agent._quota_wait(minute) == 22.0
    assert support_agent._quota_wait(daily) is None


def test_tool_error_sets_error_status() -> None:
    EXPORTER.clear()
    try:
        lookup_order("ORD-ERR-9")
    except RuntimeError:
        pass
    else:
        raise AssertionError("expected the order service timeout")
    spans = EXPORTER.get_finished_spans()
    tool = spans[-1]
    assert _attrs(tool)["openinference.span.kind"] == "TOOL"
    assert tool.status.status_code == StatusCode.ERROR
    assert "upstream order service timeout" in _attrs(tool)["output.value"]
    assert _attrs(tool)["output.mime_type"] == "application/json"


if __name__ == "__main__":
    test_turn_emits_agent_and_tool_spans()
    test_tool_call_nests_under_the_llm_span()
    test_quota_wait_distinguishes_daily_cap()
    test_tool_error_sets_error_status()
    print("span shape ok")
