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

from google.genai import errors as genai_errors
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
    attempts = [span for span in spans if span.name == "gemini.generate_content.attempt"]
    assert len(attempts) == 2
    assert all(_attrs(span)["retry.attempt"] == 1 for span in attempts)
    assert all(span.status.status_code == StatusCode.OK for span in attempts)
    assert not any(span.name == "gemini.retry.backoff" for span in spans)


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


def _ok_response(text: str):
    content = types.Content(role="model", parts=[types.Part(text=text)])
    return SimpleNamespace(candidates=[SimpleNamespace(content=content)], text=text)


def _install_sleep():
    sleeps = []
    saved = (
        support_agent.time.sleep,
        support_agent.random.uniform,
        support_agent.RETRY_MAX_ATTEMPTS,
        support_agent.RETRY_BASE_MS,
        support_agent.RETRY_MAX_BACKOFF_MS,
        support_agent.RETRY_BUDGET_MS,
        support_agent.MIN_INTERVAL_SECONDS,
        support_agent._retry_spent_ms,
    )
    support_agent.time.sleep = lambda seconds: sleeps.append(seconds)
    support_agent.random.uniform = lambda _low, _high: 1.0
    support_agent.MIN_INTERVAL_SECONDS = 0
    support_agent._retry_spent_ms = 0
    support_agent.RETRY_MAX_ATTEMPTS = 3
    support_agent.RETRY_BASE_MS = 1000
    support_agent.RETRY_MAX_BACKOFF_MS = 4000
    support_agent.RETRY_BUDGET_MS = 8000
    return sleeps, saved


def _restore_sleep(saved) -> None:
    (
        support_agent.time.sleep,
        support_agent.random.uniform,
        support_agent.RETRY_MAX_ATTEMPTS,
        support_agent.RETRY_BASE_MS,
        support_agent.RETRY_MAX_BACKOFF_MS,
        support_agent.RETRY_BUDGET_MS,
        support_agent.MIN_INTERVAL_SECONDS,
        support_agent._retry_spent_ms,
    ) = saved


def _unavailable():
    raise genai_errors.ServerError(
        503,
        {"error": {"code": 503, "status": "UNAVAILABLE", "message": "high demand"}},
    )


def _named(name: str):
    return [span for span in EXPORTER.get_finished_spans() if span.name == name]


def test_retry_503_then_succeeds() -> None:
    EXPORTER.clear()
    sleeps, saved = _install_sleep()
    calls = {"n": 0}

    def generate_content(model, contents, config):
        calls["n"] += 1
        if calls["n"] < 3:
            _unavailable()
        return _ok_response("recovered")

    client = SimpleNamespace(models=SimpleNamespace(generate_content=generate_content))
    try:
        response = support_agent._generate(client, [], None)
    finally:
        _restore_sleep(saved)
    assert response.text == "recovered"
    assert calls["n"] == 3
    assert sleeps == [1.0, 2.0]
    attempts = _named("gemini.generate_content.attempt")
    backoffs = _named("gemini.retry.backoff")
    assert [_attrs(span)["retry.attempt"] for span in attempts] == [1, 2, 3]
    assert attempts[0].status.status_code == StatusCode.ERROR
    assert attempts[1].status.status_code == StatusCode.ERROR
    assert attempts[2].status.status_code == StatusCode.OK
    assert _attrs(attempts[0])["http.response.status_code"] == 503
    assert _attrs(attempts[0])["error.type"] == "UNAVAILABLE"
    assert any(event.name == "exception" for event in attempts[0].events)
    assert [_attrs(span)["retry.backoff_ms"] for span in backoffs] == [1000, 2000]


def test_retry_caps_backoff_and_stops_after_max_attempts() -> None:
    EXPORTER.clear()
    sleeps, saved = _install_sleep()
    support_agent.RETRY_BASE_MS = 100_000
    calls = {"n": 0}

    def generate_content(model, contents, config):
        calls["n"] += 1
        _unavailable()

    client = SimpleNamespace(models=SimpleNamespace(generate_content=generate_content))
    try:
        try:
            support_agent._generate(client, [], None)
        except genai_errors.ServerError:
            pass
        else:
            raise AssertionError("expected ServerError after 3 attempts")
    finally:
        _restore_sleep(saved)
    assert calls["n"] == 3
    assert sleeps == [4.0, 4.0]
    backoffs = _named("gemini.retry.backoff")
    assert [_attrs(span)["retry.backoff_ms"] for span in backoffs] == [4000, 4000]


def test_retry_stops_when_budget_would_be_exceeded() -> None:
    EXPORTER.clear()
    sleeps, saved = _install_sleep()
    support_agent.RETRY_BUDGET_MS = 1500
    calls = {"n": 0}

    def generate_content(model, contents, config):
        calls["n"] += 1
        _unavailable()

    client = SimpleNamespace(models=SimpleNamespace(generate_content=generate_content))
    try:
        try:
            support_agent._generate(client, [], None)
        except support_agent.GeminiRetryError:
            pass
        else:
            raise AssertionError("expected GeminiRetryError")
    finally:
        _restore_sleep(saved)
    assert calls["n"] == 2
    assert sleeps == [1.0]
    assert [_attrs(span)["retry.backoff_ms"] for span in _named("gemini.retry.backoff")] == [1000]


def test_no_retry_on_client_error() -> None:
    EXPORTER.clear()
    sleeps, saved = _install_sleep()
    calls = {"n": 0}

    def generate_content(model, contents, config):
        calls["n"] += 1
        raise genai_errors.ClientError(
            400,
            {"error": {"code": 400, "status": "INVALID_ARGUMENT", "message": "bad"}},
        )

    client = SimpleNamespace(models=SimpleNamespace(generate_content=generate_content))
    try:
        try:
            support_agent._generate(client, [], None)
        except genai_errors.ClientError:
            pass
        else:
            raise AssertionError("expected ClientError")
    finally:
        _restore_sleep(saved)
    assert calls["n"] == 1
    assert sleeps == []
    assert _named("gemini.retry.backoff") == []
    attempt = _named("gemini.generate_content.attempt")[0]
    assert attempt.status.status_code == StatusCode.ERROR
    assert _attrs(attempt)["http.response.status_code"] == 400


def test_429_retry_delay_beyond_budget_does_not_retry() -> None:
    EXPORTER.clear()
    sleeps, saved = _install_sleep()
    calls = {"n": 0}

    def generate_content(model, contents, config):
        calls["n"] += 1
        raise genai_errors.ClientError(
            429,
            {
                "error": {
                    "code": 429,
                    "status": "RESOURCE_EXHAUSTED",
                    "message": "quota",
                    "details": [
                        {"quotaId": "GenerateRequestsPerMinutePerProjectPerModel-FreeTier"},
                        {"retryDelay": "22s"},
                    ],
                }
            },
        )

    client = SimpleNamespace(models=SimpleNamespace(generate_content=generate_content))
    try:
        try:
            support_agent._generate(client, [], None)
        except support_agent.GeminiRetryError as exc:
            assert "22000ms" in str(exc)
        else:
            raise AssertionError("expected GeminiRetryError")
    finally:
        _restore_sleep(saved)
    assert calls["n"] == 1
    assert sleeps == []
    assert _named("gemini.retry.backoff") == []


def test_429_daily_cap_does_not_retry() -> None:
    EXPORTER.clear()
    sleeps, saved = _install_sleep()
    calls = {"n": 0}

    def generate_content(model, contents, config):
        calls["n"] += 1
        raise genai_errors.ClientError(
            429,
            {
                "error": {
                    "details": [
                        {"quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier"}
                    ]
                }
            },
        )

    client = SimpleNamespace(models=SimpleNamespace(generate_content=generate_content))
    try:
        try:
            support_agent._generate(client, [], None)
        except SystemExit:
            pass
        else:
            raise AssertionError("expected SystemExit for the daily cap")
    finally:
        _restore_sleep(saved)
    assert calls["n"] == 1
    assert sleeps == []


if __name__ == "__main__":
    test_turn_emits_agent_and_tool_spans()
    test_tool_call_nests_under_the_llm_span()
    test_quota_wait_distinguishes_daily_cap()
    test_tool_error_sets_error_status()
    test_retry_503_then_succeeds()
    test_retry_caps_backoff_and_stops_after_max_attempts()
    test_retry_stops_when_budget_would_be_exceeded()
    test_no_retry_on_client_error()
    test_429_retry_delay_beyond_budget_does_not_retry()
    test_429_daily_cap_does_not_retry()
    print("span shape ok")
