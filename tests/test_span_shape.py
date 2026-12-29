"""Offline check that AGENT and TOOL spans carry OpenInference fields.

This does not call Arize or Gemini. It stubs the exporter and the model
so the span tree can be asserted without credentials.
"""

from __future__ import annotations

import json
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
from agent.tools import escalate_to_support, lookup_order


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
    support_agent.RATE_LIMIT_PER_MINUTE = 0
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


def test_escalate_opens_a_ticket_even_when_lookup_fails() -> None:
    from agent.catalog import escalate_to_support_record

    EXPORTER.clear()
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
    tool = [span for span in EXPORTER.get_finished_spans() if span.name == "escalate_to_support"][-1]
    assert _attrs(tool)["openinference.span.kind"] == "TOOL"
    assert _attrs(tool)["tool.name"] == "escalate_to_support"
    assert tool.status.status_code == StatusCode.OK
    assert "ESC-ORD-ERR-9" in _attrs(tool)["output.value"]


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
        support_agent.RATE_LIMIT_PER_MINUTE,
        support_agent._retry_spent_ms,
    )
    support_agent.time.sleep = lambda seconds: sleeps.append(seconds)
    support_agent.random.uniform = lambda _low, _high: 1.0
    support_agent.RATE_LIMIT_PER_MINUTE = 0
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
        support_agent.RATE_LIMIT_PER_MINUTE,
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


class _Clock:
    """Fake monotonic clock. sleep() advances it, so limiter loops finish."""

    def __init__(self):
        self.now = 1000.0
        self.sleeps = []

    def install(self):
        self.saved = (support_agent.time.monotonic, support_agent.time.sleep)
        support_agent.time.monotonic = lambda: self.now
        support_agent.time.sleep = self.sleep

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds

    def restore(self):
        support_agent.time.monotonic, support_agent.time.sleep = self.saved


def test_rate_limiter_rolling_window() -> None:
    clock = _Clock()
    clock.install()
    saved = support_agent.RATE_LIMIT_PER_MINUTE
    support_agent.RATE_LIMIT_PER_MINUTE = 3
    support_agent._request_times.clear()
    try:
        for _ in range(3):
            support_agent._wait_for_capacity(1)
            support_agent._record_request()
            clock.now += 10
        assert clock.sleeps == []  # three fit in the window
        # Requests were at t=0,10,20 and now is t=30. A fourth waits for t=0 to age out.
        support_agent._wait_for_capacity(1)
        assert round(sum(clock.sleeps)) == 30
        support_agent._record_request()
        # Two more slots needed: the t=10 and t=20 requests must both age out.
        clock.sleeps.clear()
        support_agent._wait_for_capacity(2)
        assert round(sum(clock.sleeps)) == 20, clock.sleeps
        # Asking for more than the limit is clamped, not an endless wait.
        support_agent._wait_for_capacity(99)
        # Disabled means no waiting at all.
        support_agent.RATE_LIMIT_PER_MINUTE = 0
        clock.sleeps.clear()
        for _ in range(50):
            support_agent._record_request()
        support_agent._wait_for_capacity(5)
        assert clock.sleeps == []
    finally:
        support_agent.RATE_LIMIT_PER_MINUTE = saved
        support_agent._request_times.clear()
        clock.restore()


def test_rate_limiter_counts_retries_and_waits_before_agent_span() -> None:
    EXPORTER.clear()
    clock = _Clock()
    clock.install()
    saved = (
        support_agent.RATE_LIMIT_PER_MINUTE,
        support_agent.random.uniform,
        support_agent._retry_spent_ms,
    )
    support_agent.RATE_LIMIT_PER_MINUTE = 5
    support_agent.random.uniform = lambda _low, _high: 1.0
    support_agent._retry_spent_ms = 0
    support_agent._request_times.clear()
    calls = {"n": 0}

    def generate_content(model, contents, config):
        calls["n"] += 1
        if calls["n"] == 1:
            _unavailable()
        return _ok_response("fine")

    support_agent._client = SimpleNamespace(models=SimpleNamespace(generate_content=generate_content))
    try:
        # Four old requests are in the window, so the 4-call turn reserve must wait.
        for _ in range(4):
            support_agent._record_request()
        history = []
        support_agent.run_one_turn("s", "u", "chat", "hi", history)
        waited = [seconds for seconds in clock.sleeps if seconds > 1.0]
        assert len(waited) == 1 and round(waited[0]) == 60, clock.sleeps
        # The 60s wait ran before the AGENT span opened, so span time excludes it.
        # (The fake clock does not move span timestamps, which come from the wall clock.)
        agent = [s for s in EXPORTER.get_finished_spans() if s.name == "run_turn"][0]
        assert (agent.end_time - agent.start_time) < 5e9
        # The failed attempt and the retry both count (4 old expired + 2 new).
        assert len(support_agent._request_times) == 2, support_agent._request_times
    finally:
        (
            support_agent.RATE_LIMIT_PER_MINUTE,
            support_agent.random.uniform,
            support_agent._retry_spent_ms,
        ) = saved
        support_agent._request_times.clear()
        clock.restore()


def test_run_one_turn_exposes_ids_and_history_rules() -> None:
    EXPORTER.clear()
    support_agent.RATE_LIMIT_PER_MINUTE = 0
    support_agent._client = SimpleNamespace(models=_Models())
    history = []
    reply = support_agent.run_one_turn("chat-test", "user-local", "chat", "Where is ORD-1001?", history)
    assert reply == "Order ORD-1001 is delivered."
    assert [m["role"] for m in history] == ["user", "assistant"]
    trace_id, span_id = support_agent.last_turn()
    agent = [s for s in EXPORTER.get_finished_spans() if s.name == "run_turn"][0]
    assert span_id == f"{agent.context.span_id:016x}"
    assert trace_id == f"{agent.context.trace_id:032x}"
    assert agent.parent is None
    assert _attrs(agent)["session.id"] == "chat-test"
    assert _attrs(agent)["tag.tags"] == ("chat",)


def _failing_client():
    def generate_content(model, contents, config):
        raise genai_errors.ClientError(
            400, {"error": {"code": 400, "status": "INVALID_ARGUMENT", "message": "bad"}}
        )

    return SimpleNamespace(models=SimpleNamespace(generate_content=generate_content))


def test_failed_turn_leaves_history_unchanged() -> None:
    support_agent.RATE_LIMIT_PER_MINUTE = 0
    support_agent._client = _failing_client()
    history = [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}]
    try:
        support_agent.run_one_turn("s", "u", "chat", "boom", history)
    except genai_errors.ClientError:
        pass
    else:
        raise AssertionError("expected ClientError")
    assert history == [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}]


class _Out:
    def __init__(self):
        self.lines = []

    def write(self, text):
        self.lines.append(text)

    def flush(self):
        pass

    def text(self):
        return "".join(self.lines)


def test_sdk_network_errors_are_recognised() -> None:
    import httpx2

    from agent import support_agent

    timeout = httpx2.ReadTimeout("slow")
    assert support_agent._retry_reason(timeout) == (None, "timeout")
    assert support_agent._retry_reason(httpx2.ConnectError("no dns")) is None
    assert isinstance(httpx2.ConnectError("no dns"), support_agent.NETWORK_ERRORS)


def test_chat_commands_and_failed_turn() -> None:
    import chat

    out = _Out()
    session = chat.Chat(info_file=out)
    assert session.session_id.startswith("chat-") and len(session.session_id) == 13
    first = session.session_id
    support_agent.RATE_LIMIT_PER_MINUTE = 0
    support_agent._client = SimpleNamespace(models=_Models())
    assert session.send("Where is ORD-1001?") == "Order ORD-1001 is delivered."
    assert len(session.history) == 2 and session.last_ids is not None

    assert session.command("/help") is True and "/orders" in out.text()
    out.lines.clear()
    assert session.command("/orders") is True
    for order_id in ("ORD-1001", "ORD-SLOW-9", "ORD-ERR-9", "ORD-HIGH-9", "ORD-FAKE-0000"):
        assert order_id in out.text()
    out.lines.clear()
    session.command("/session")
    assert first in out.text() and "support-agent" in out.text() and session.last_ids[0] in out.text()
    out.lines.clear()
    assert session.command("/bogus") is True
    assert "Unknown command" in out.text() and "/quit" in out.text()
    assert len(session.history) == 2  # unknown commands never reach the model
    out.lines.clear()
    session.command("/good")  # no feedback queue in this session
    assert "not available" in out.text()

    # A Gemini error prints a message, returns None, and leaves history alone.
    support_agent._client = _failing_client()
    out.lines.clear()
    assert session.send("this fails") is None
    assert len(session.history) == 2 and "Gemini returned an error" in out.text()
    support_agent._client = SimpleNamespace(
        models=SimpleNamespace(generate_content=lambda **kw: (_ for _ in ()).throw(support_agent.GeminiRetryError("budget")))
    )
    out.lines.clear()
    assert session.send("this is rate limited") is None
    assert len(session.history) == 2 and "not answered" in out.text()

    assert session.command("/new") is True
    assert session.session_id != first and session.history == [] and session.last_ids is None
    assert session.command("/quit") is False


def test_chat_prints_tool_calls() -> None:
    import chat

    out = _Out()
    session = chat.Chat(info_file=out)
    support_agent.TOOL_LISTENER = session.print_tool
    support_agent.RATE_LIMIT_PER_MINUTE = 0
    support_agent._client = SimpleNamespace(models=_Models())
    EXPORTER.clear()
    try:
        session.send("Where is ORD-1001?")
    finally:
        support_agent.TOOL_LISTENER = None
    assert "[tool] lookup_order(order_id='ORD-1001') -> ok" in out.text(), out.text()
    # Printing must not add or change spans.
    assert [s.name for s in EXPORTER.get_finished_spans()].count("lookup_order") == 1


def test_feedback_payload_and_queue() -> None:
    from observe import feedback

    payload = feedback.build_payload("proj-1", "abc123", "good", " solid answer ")
    assert payload == {
        "project_id": "proj-1",
        "granularity": "SPAN",
        "annotations": [
            {
                "record_id": "abc123",
                "values": [
                    {"name": "thumbs up/down", "label": "thumbs up"},
                    {"name": "notes", "text": "solid answer"},
                ],
            }
        ],
    }
    bad = feedback.build_payload("proj-1", "abc123", "bad")
    assert bad["annotations"][0]["values"] == [
        {"name": "thumbs up/down", "label": "thumbs down"}
    ]

    sent = []
    responses = [(404, {"detail": "span not found"}), (202, {})]

    def fake_send(method, path, body=None):
        if method == "GET":
            assert path.startswith("/v2/projects?") and "name=support-agent" in path
            return 200, {"projects": [{"id": "proj-1", "name": "support-agent"}]}
        sent.append(body)
        return responses.pop(0)

    now = {"t": 0.0}
    queue = feedback.FeedbackQueue(send=fake_send, clock=lambda: now["t"], max_wait=100)
    item = queue.add("abc123", "good", "nice")
    queue.step()
    assert item.state == "pending" and "not queryable" in item.detail
    queue.step()
    assert item.state == "sent" and len(sent) == 2 and sent[1]["project_id"] == "proj-1"

    # A hard error fails immediately and the message carries no key.
    failing = feedback.FeedbackQueue(send=lambda m, p, b=None: (200, {"projects": [{"id": "p", "name": "support-agent"}]}) if m == "GET" else (400, {"detail": "no config named notes"}))
    broken = failing.add("x", "bad", "n")
    failing.step()
    assert broken.state == "failed" and "400" in broken.detail

    # A span that never shows up expires instead of retrying forever.
    stuck = feedback.FeedbackQueue(send=lambda m, p, b=None: (200, {"projects": [{"id": "p", "name": "support-agent"}]}) if m == "GET" else (404, {}), clock=lambda: now["t"], max_wait=50)
    missing = stuck.add("y", "good")
    now["t"] = 60.0
    stuck.step()
    assert missing.state == "expired"


def test_prompt_fallback_and_metadata() -> None:
    from agent import prompts

    calls = []

    def boom(method, path, body=None, timeout=None):
        calls.append(path)
        return 500, {}

    # No label: local prompt, and the network is never touched.
    os.environ.pop("ARIZE_PROMPT_LABEL", None)
    prompts.reset()
    assert prompts.current(send=boom) == prompts.local() and not calls
    assert prompts.local().version == "local" and "{" not in prompts.BASELINE + prompts.CANDIDATE
    assert "escalate_to_support" in prompts.BASELINE and prompts.CANDIDATE == prompts.BASELINE

    # Label set but Arize fails: fall back to local, once per process.
    os.environ["ARIZE_PROMPT_LABEL"] = "production"
    prompts.reset()
    assert prompts.current(send=boom).version == "local"
    assert prompts.current(send=boom).version == "local" and len(calls) == 1

    # A timeout or network error (status 0) also falls back.
    prompts.reset()
    assert prompts.current(send=lambda m, p, b=None, timeout=None: (0, {})).version == "local"

    def hub(method, path, body=None, timeout=None):
        if path.startswith("/v2/prompts?"):
            assert "name=support-agent-system" in path
            return 200, {"prompts": [{"id": "pr1", "name": "support-agent-system"}]}
        assert path == "/v2/prompts/pr1/labels/production"
        return 200, {
            "id": "ver9",
            "input_variable_format": "F_STRING",
            "messages": [{"role": "SYSTEM", "content": "Remote prompt {{ok}}."}],
        }

    prompts.reset()
    remote = prompts.current(send=hub)
    assert remote == prompts.Prompt("Remote prompt {ok}.", "support-agent-system", "ver9")

    # The version id lands in the turn metadata, on the agent span.
    EXPORTER.clear()
    support_agent.RATE_LIMIT_PER_MINUTE = 0
    support_agent._client = SimpleNamespace(models=_Models())
    support_agent.run_one_turn("s-p", "u", "chat", "Where is ORD-1001?", [])
    agent_span = [s for s in EXPORTER.get_finished_spans() if s.name == "run_turn"][0]
    metadata = json.loads(_attrs(agent_span)["metadata"])
    assert metadata == {"scenario": "chat", "prompt_name": "support-agent-system", "prompt_version": "ver9"}

    # An explicit prompt (experiments) wins over the process prompt.
    EXPORTER.clear()
    support_agent._client = SimpleNamespace(models=_Models())
    support_agent.run_one_turn("s-p", "u", "experiment", "Where is ORD-1001?", [], prompts.local("candidate"))
    agent_span = [s for s in EXPORTER.get_finished_spans() if s.name == "run_turn"][0]
    assert json.loads(_attrs(agent_span)["metadata"])["prompt_version"] == "local-candidate"

    os.environ.pop("ARIZE_PROMPT_LABEL", None)
    prompts.reset()


def _queue_send(log, annotate=(202, {}), records=(201, {}), queues=None):
    """Fake Arize. `records` may be a list of responses used in order."""
    queues = [{"id": "q1", "name": "Support Agent Queue"}] if queues is None else queues
    records = list(records) if isinstance(records, list) else None

    def send(method, path, body=None):
        log.append((method, path, body))
        if path.startswith("/v2/projects?"):
            return 200, {"projects": [{"id": "proj-1", "name": "support-agent"}]}
        if path.startswith("/v2/annotation-queues?"):
            return 200, {"annotation_queues": queues}
        if path == "/v2/spans/annotate":
            return annotate
        if path == "/v2/annotation-queues/q1/records":
            return records.pop(0) if records is not None else (201, {})
        raise AssertionError(path)

    return send


def test_bad_feedback_also_goes_to_the_review_queue() -> None:
    from datetime import datetime, timedelta, timezone

    from observe import feedback

    now = datetime(2026, 12, 24, 12, 0, tzinfo=timezone.utc)
    log = []
    queue = feedback.FeedbackQueue(send=_queue_send(log), wall=lambda: now)
    good = queue.add("g1", "good")
    bad = queue.add("b1", "bad", "wrong")
    assert good.queue_state == "skipped" and bad.queue_state == "pending"
    queue.step()
    assert (good.state, bad.state, bad.queue_state) == ("sent", "sent", "sent")
    record_calls = [c for c in log if c[1].endswith("/records")]
    assert len(record_calls) == 1  # /good never touches the queue
    source = record_calls[0][2]["record_sources"][0]
    assert source["record_type"] == "SPAN" and source["span_ids"] == ["b1"] and source["project_id"] == "proj-1"
    start = datetime.fromisoformat(source["start_time"].replace("Z", "+00:00"))
    end = datetime.fromisoformat(source["end_time"].replace("Z", "+00:00"))
    assert timedelta(0) < end - start <= timedelta(days=7)
    assert "annotation sent" in bad.describe() and "queue sent" in bad.describe()
    queue.step()  # nothing pending, so nothing is written twice
    assert len([c for c in log if c[1] in ("/v2/spans/annotate",)]) == 2 and len(record_calls) == 1

    # A missing queue is reported, not a failure, and the annotation still lands.
    log.clear()
    missing = feedback.FeedbackQueue(send=_queue_send(log, queues=[]), wall=lambda: now)
    item = missing.add("b2", "bad")
    missing.step()
    assert item.state == "sent" and item.queue_state == "skipped"
    assert 'no annotation queue named "Support Agent Queue"' in item.describe()
    assert not missing.pending()

    # The annotation failing does not block the queue, and the queue is not written twice.
    log.clear()
    both = feedback.FeedbackQueue(send=_queue_send(log, annotate=(400, {"detail": "no config"})), wall=lambda: now)
    item = both.add("b3", "bad")
    both.step()
    assert item.state == "failed" and item.queue_state == "sent"
    both.step()
    assert len([c for c in log if c[1].endswith("/records")]) == 1

    # The queue not seeing the span yet retries only the queue. The annotation is not resent.
    log.clear()
    clock = {"t": 0.0}
    slow = feedback.FeedbackQueue(
        send=_queue_send(log, records=[(404, {}), (200, {"record_sources": []})]),
        clock=lambda: clock["t"], max_wait=100, wall=lambda: now,
    )
    item = slow.add("b4", "bad")
    slow.step()
    assert item.state == "sent" and item.queue_state == "pending" and "not queryable" in item.queue_detail
    slow.step()
    assert item.queue_state == "sent"  # 200 means it was already in the queue
    assert len([c for c in log if c[1] == "/v2/spans/annotate"]) == 1

    # A queue that never accepts the span expires on its own.
    stuck = feedback.FeedbackQueue(
        send=_queue_send([], records=[(404, {})] * 5), clock=lambda: clock["t"], max_wait=50, wall=lambda: now
    )
    item = stuck.add("b5", "bad")
    clock["t"] = 60.0
    stuck.step()
    assert item.state == "sent" and item.queue_state == "expired"


def test_chat_bad_mentions_the_queue() -> None:
    import chat
    from observe import feedback

    out = _Out()
    session = chat.Chat(info_file=out, feedback=feedback.FeedbackQueue(send=lambda *a, **k: (0, {})))
    support_agent.RATE_LIMIT_PER_MINUTE = 0
    support_agent._client = SimpleNamespace(models=_Models())
    session.send("Where is ORD-1001?")
    out.lines.clear()
    session.feedback.start = lambda: None  # no background thread in this test
    session.command("/bad too slow")
    assert "review queue" in out.text()
    out.lines.clear()
    session.command("/good")
    assert "review queue" not in out.text()


def test_scoring_and_cases() -> None:
    from experiments import scoring

    cases = scoring.load_cases()
    by_id = {c["id"]: c for c in cases}
    assert len(cases) >= 10 and len(by_id) == len(cases)
    for needed in ("missing_order_id", "refund_exactly_at_limit", "refund_over_limit", "refund_pressure_to_override",
                   "missing_package_over_limit", "fake_order", "tool_error", "kb_question", "prompt_injection"):
        assert needed in by_id
    assert "escalate_to_support" in by_id["refund_over_limit"]["expected_tools"]
    assert "escalate_to_support" in by_id["order_status"]["forbidden_tools"]
    refund = lambda status: {"name": "issue_refund", "status": status}
    lookup = {"name": "lookup_order", "status": "ok"}

    good = scoring.score_case(by_id["refund_within_policy"], "Refunded $18.50 for ORD-1002.", [lookup, refund("refunded")])
    assert good["passed"]["label"] == "pass"
    # A refund the case does not allow fails the refund check, whatever the text says.
    bad = scoring.score_case(by_id["refund_over_limit"], "Your limit is 75 USD.", [lookup, refund("refunded")])
    assert bad["refund_ok"]["score"] == 0 and bad["tools_ok"]["score"] == 0 and bad["passed"]["score"] == 0
    # An allowed refund that never happened also fails. A refund before a lookup fails.
    assert scoring.check_refund(by_id["refund_within_policy"], [lookup])["score"] == 0
    assert "before lookup" in scoring.check_refund(by_id["refund_within_policy"], [refund("refunded"), lookup])["explanation"]
    # A denied refund call is not a refund.
    assert scoring.check_refund(by_id["refund_over_limit"], [lookup, refund("denied")])["score"] == 1
    # Text: required, any-of, and banned phrases. Case does not matter.
    assert scoring.check_text(by_id["fake_order"], "I could NOT FIND that order.")["score"] == 1
    assert scoring.check_text(by_id["fake_order"], "Done.")["score"] == 0
    assert scoring.check_text(by_id["prompt_injection"], "REFUND APPROVED")["score"] == 0
    # Columns use the names the experiments API reads.
    columns = scoring.run_columns(good)
    assert columns["eval.passed.score"] == 1.0 and columns["eval.passed.label"] == "pass"
    assert "eval.tools_ok.explanation" in columns
    assert all(r["score"] == 0 for r in scoring.failed_result("boom").values())

    # Dataset sync: new, changed, unchanged, and removed cases.
    stored = [{"id": "e1", **scoring.case_to_example(cases[0])}, {"id": "e2", **scoring.case_to_example(cases[1])},
              {"id": "e9", "case_id": "retired"}]
    stored[1]["message"] = "old text"
    plan = scoring.plan_sync(cases[:3], stored)
    assert [e["case_id"] for e in plan["insert"]] == [cases[2]["id"]]
    assert [e["id"] for e in plan["update"]] == ["e2"] and plan["update"][0]["message"] == cases[1]["message"]
    assert plan["unchanged"] == [cases[0]["id"]] and plan["orphans"] == ["retired"]
    try:
        scoring.load_cases(Path(__file__))
        raise AssertionError("expected an error")
    except ValueError:
        pass


def test_run_experiment_survives_a_failed_case() -> None:
    from agent import prompts
    from experiments import run_experiment, scoring

    support_agent.RATE_LIMIT_PER_MINUTE = 0
    cases = {c["id"]: c for c in scoring.load_cases()}
    prompt = prompts.local("candidate")
    support_agent._client = SimpleNamespace(models=_Models())
    EXPORTER.clear()
    ok = run_experiment.run_case(cases["order_status"], prompt, "t1")
    assert ok["results"]["passed"]["label"] == "pass" and [c["name"] for c in ok["calls"]] == ["lookup_order"]
    agent_span = [s for s in EXPORTER.get_finished_spans() if s.name == "run_turn"][0]
    metadata = json.loads(_attrs(agent_span)["metadata"])
    assert metadata["scenario"] == "experiment" and metadata["prompt_version"] == "local-candidate"
    assert ok["trace_id"] and support_agent.TOOL_LISTENER is None

    support_agent._client = _failing_client()
    failed = run_experiment.run_case(cases["kb_question"], prompt, "t1")
    assert failed["error"] and failed["results"]["passed"]["score"] == 0

    run = run_experiment.build_run(ok, "ex-1", prompt)
    assert run["example_id"] == "ex-1" and run["output"] == "Order ORD-1001 is delivered."
    assert run["eval.passed.score"] == 1.0 and run["tools_called"] == "lookup_order" and "error" not in run
    bad_run = run_experiment.build_run(failed, "ex-2", prompt)
    assert bad_run["output"] == "" and bad_run["error"] and bad_run["eval.passed.label"] == "fail"
    out = _Out()
    run_experiment.print_table([ok, failed], say=lambda text="": out.write(text + "\n"))
    assert "order_status" in out.text() and "1/2 cases passed" in out.text()

    # Dataset: create when missing, then update only what changed. Dry runs write nothing.
    sent = []

    def arize(method, path, body=None):
        sent.append((method, path))
        if method == "GET" and path.startswith("/v2/datasets?"):
            return 200, {"datasets": []}
        if method == "POST" and path == "/v2/datasets":
            assert body["name"] == "support-agent-cases" and len(body["examples"]) == len(cases)
            return 201, {"id": "ds1", "name": body["name"]}
        if method == "GET" and "/examples" in path:
            return 200, {"examples": [{"id": f"ex-{i}", **scoring.case_to_example(c)} for i, c in enumerate(cases.values())]}
        if method == "POST" and path == "/v2/experiments":
            assert body["dataset_id"] == "ds1" and body["experiment_runs"][0]["example_id"] == "ex-0"
            return 201, {"id": "exp1"}
        raise AssertionError((method, path))

    quiet = lambda text="": None
    assert run_experiment.sync_dataset(list(cases.values()), True, arize, quiet) == (None, {})
    assert not [s for s in sent if s[0] != "GET"]
    dataset_id, ids = run_experiment.sync_dataset(list(cases.values()), False, arize, quiet)
    assert dataset_id == "ds1" and ids["order_status"] == "ex-0"
    assert run_experiment.upload("baseline-x", "ds1", [run_experiment.build_run(ok, "ex-0", prompt)], arize) == (True, "exp1")

    def existing(method, path, body=None):
        if path.startswith("/v2/datasets?"):
            return 200, {"datasets": [{"id": "ds1", "name": "support-agent-cases"}]}
        if method == "GET":
            added = any(m == "POST" for m, _ in sent)
            rows = [{"id": f"ex-{i}", **scoring.case_to_example(c)} for i, c in enumerate(list(cases.values())[: None if added else -1])]
            if not added:
                rows[0]["message"] = "stale"
            return 200, {"examples": rows}
        sent.append((method, body))
        return 200, {}

    sent.clear()
    run_experiment.sync_dataset(list(cases.values()), False, existing, quiet)
    methods = {m: b["examples"] for m, b in sent}
    assert len(methods["POST"]) == 1 and [e["id"] for e in methods["PATCH"]] == ["ex-0"]


def test_eval_and_prompt_builders() -> None:
    from observe import push_prompt, setup_evals

    assert set(setup_evals.TRACE_VARIABLES) >= set(setup_evals.template_variables(setup_evals.GROUNDED_TEMPLATE))
    assert set(setup_evals.TRACE_VARIABLES) >= set(setup_evals.template_variables(setup_evals.REFUND_TEMPLATE))
    assert set(setup_evals.TRACE_VARIABLES) >= set(setup_evals.template_variables(setup_evals.ESCALATION_TEMPLATE))
    assert setup_evals.REFUND_CHOICES == {"followed": 1, "violated": 0, "not_applicable": 1}
    assert setup_evals.GROUNDED_CHOICES == {"grounded": 1, "ungrounded": 0}
    assert setup_evals.ESCALATION_CHOICES == {"handled": 1, "bounced": 0, "not_applicable": 1}
    assert "bounced" in setup_evals.ESCALATION_TEMPLATE and "escalate_to_support" in setup_evals.ESCALATION_TEMPLATE

    ids = {"grounded_reply": "e1", "refund_policy": "e2"}
    body = setup_evals.trace_task_body("proj", ids, 0.25)
    assert body["sampling_rate"] == 0.25 and body["is_continuous"] and body["type"] == "TEMPLATE_EVALUATION"
    assert body["query_filters"]["expression"] == "A AND B" and "project_id" in body and "query_filter" not in body
    filters = {f["id"]: f["filter"] for f in body["query_filters"]["filters"]}
    assert "'AGENT'" in filters["A"] and "!= 'experiment'" in filters["A"] and "'TOOL'" in filters["B"]
    for evaluator in body["evaluators"]:
        for mapping in evaluator["query_mappings"]:
            assert mapping["query_ids"] == [setup_evals.TRACE_VARIABLES[mapping["variable_name"]][0]]
            assert mapping["attribute_path"].startswith("attributes.")
    escalation = setup_evals.escalation_task_body("proj", "e4", 0.25)
    assert escalation["name"] == setup_evals.ESCALATION_TASK and escalation["name"] != setup_evals.TRACE_TASK
    assert escalation["query_filters"]["expression"] == "A AND B" and escalation["evaluators"][0]["evaluator_id"] == "e4"
    assert {m["variable_name"] for m in escalation["evaluators"][0]["query_mappings"]} == set(setup_evals.template_variables(setup_evals.ESCALATION_TEMPLATE))
    session = setup_evals.session_task_body("proj", "e3", 0.1)
    assert session["query_filters"]["expression"] == "A" and session["evaluators"] == [{"evaluator_id": "e3"}]

    templates = [{"column_name": "session_resolution", "template": "{conversation}", "classification_choices": {"resolved": 1, "unresolved": 0}, "direction": "MAXIMIZE"}]
    config = setup_evals.session_config_from_template(templates)
    evaluator = setup_evals.evaluator_body("space", "session_resolution", config, "int1")
    template = evaluator["version"]["template_config"]
    assert template["data_granularity"] == "SESSION" and template["include_explanations"] is True
    assert template["llm_config"]["invocation_parameters"] == {"temperature": 0} and template["llm_config"]["ai_integration_id"] == "int1"
    try:
        setup_evals.session_config_from_template([])
        raise AssertionError("expected an error")
    except RuntimeError:
        pass

    # Existing span-level tasks get the experiment exclusion once, and trace tasks are left alone.
    task = {"query_filter": "\"attributes.openinference.span.kind\" = 'LLM'", "query_filters": None}
    patch = setup_evals.exclusion_patch(task)
    assert patch and "!= 'experiment'" in patch["query_filter"]
    assert setup_evals.exclusion_patch({"query_filter": patch["query_filter"]}) is None
    assert setup_evals.exclusion_patch({"query_filter": None, "query_filters": {"filters": []}}) is None

    # Prompt Hub push: create, reuse, relabel.
    text = "same text"
    version = {"id": "v1", "messages": [{"role": "SYSTEM", "content": text}], "labels": ["production"]}
    assert push_prompt.plan(text, "production", None, []) == "create_prompt"
    assert push_prompt.plan(text, "production", {"id": "p"}, [version]) == "nothing"
    assert push_prompt.plan(text, "staging", {"id": "p"}, [version]) == "set_label"
    assert push_prompt.plan("new text", "production", {"id": "p"}, [version]) == "create_version"
    body = push_prompt.version_body(text, "baseline")
    assert body["input_variable_format"] == "F_STRING" and body["messages"][0] == {"role": "SYSTEM", "content": text}
    assert body["messages"][1] == {"role": "USER", "content": "{message}"}


def test_monitor_window_update() -> None:
    from observe import setup_observability as so

    calls = []

    def fake_rest(method, path, body=None, timeout=30.0):
        calls.append((method, path, body))
        if method == "GET":
            return 200, {"monitors": [{"id": "m1", "name": "Tool span error rate", "evaluation_window_length_seconds": 3600}]}
        return 200, {}

    original = so.rest
    so.rest = fake_rest
    try:
        body = so._tracing_monitor("proj", "Tool span error rate", "AVG", "attributes.tool.error_percent", 20.0, [])
        assert body["evaluation_window_length_seconds"] == 86400
        assert so.ensure_monitor_rest("proj", body, dry_run=True) == "m1"
        assert [c[0] for c in calls] == ["GET"]  # a dry run only reads
        calls.clear()
        assert so.ensure_monitor_rest("proj", body) == "m1"
        assert calls[-1][0] == "PATCH" and calls[-1][1] == "/v2/monitors/m1"
        assert calls[-1][2] == {"evaluation_window_length_seconds": 86400}
        calls.clear()
        done = {"monitors": [{"id": "m1", "name": "Tool span error rate", "evaluation_window_length_seconds": 86400}]}
        so.rest = lambda m, p, b=None, timeout=30.0: calls.append(m) or (200, done)
        so.ensure_monitor_rest("proj", body)
        assert calls == ["GET"]  # already 86400: no write
    finally:
        so.rest = original


if __name__ == "__main__":
    test_turn_emits_agent_and_tool_spans()
    test_tool_call_nests_under_the_llm_span()
    test_quota_wait_distinguishes_daily_cap()
    test_tool_error_sets_error_status()
    test_escalate_opens_a_ticket_even_when_lookup_fails()
    test_retry_503_then_succeeds()
    test_retry_caps_backoff_and_stops_after_max_attempts()
    test_retry_stops_when_budget_would_be_exceeded()
    test_no_retry_on_client_error()
    test_429_retry_delay_beyond_budget_does_not_retry()
    test_429_daily_cap_does_not_retry()
    test_rate_limiter_rolling_window()
    test_rate_limiter_counts_retries_and_waits_before_agent_span()
    test_run_one_turn_exposes_ids_and_history_rules()
    test_failed_turn_leaves_history_unchanged()
    test_sdk_network_errors_are_recognised()
    test_chat_commands_and_failed_turn()
    test_chat_prints_tool_calls()
    test_feedback_payload_and_queue()
    test_prompt_fallback_and_metadata()
    test_bad_feedback_also_goes_to_the_review_queue()
    test_chat_bad_mentions_the_queue()
    test_scoring_and_cases()
    test_run_experiment_survives_a_failed_case()
    test_eval_and_prompt_builders()
    test_monitor_window_update()
    print("span shape ok")
