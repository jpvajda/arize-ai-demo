"""Gemini retries: what is retried, how long it waits, and when it gives up."""

from __future__ import annotations

from types import SimpleNamespace

import httpx2
import pytest
from google.genai import errors as genai_errors
from opentelemetry.trace import StatusCode

import fakes
from agent import support_agent
from fakes import attrs


def _generate(fake_gemini, *steps, **kwargs):
    """Script the model and call the retry loop directly."""
    models = fake_gemini(*steps, **kwargs)
    return models, lambda: support_agent._generate(SimpleNamespace(models=models), [], None)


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


def test_retry_503_then_succeeds(fake_gemini, no_sleep, spans) -> None:
    models, generate = _generate(
        fake_gemini,
        fakes.server_error(503),
        fakes.server_error(503),
        fakes.text_response("recovered"),
    )
    response = generate()
    assert response.text == "recovered"
    assert models.count == 3
    assert no_sleep == [1.0, 2.0]
    attempts = spans.named("gemini.generate_content.attempt")
    backoffs = spans.named("gemini.retry.backoff")
    assert [attrs(span)["retry.attempt"] for span in attempts] == [1, 2, 3]
    assert attempts[0].status.status_code == StatusCode.ERROR
    assert attempts[1].status.status_code == StatusCode.ERROR
    assert attempts[2].status.status_code == StatusCode.OK
    assert attrs(attempts[0])["http.response.status_code"] == 503
    assert attrs(attempts[0])["error.type"] == "UNAVAILABLE"
    assert any(event.name == "exception" for event in attempts[0].events)
    assert [attrs(span)["retry.backoff_ms"] for span in backoffs] == [1000, 2000]


def test_retry_caps_backoff_and_stops_after_max_attempts(
    fake_gemini, no_sleep, spans, monkeypatch
) -> None:
    monkeypatch.setattr(support_agent, "RETRY_BASE_MS", 100_000)
    models, generate = _generate(fake_gemini, fakes.server_error(503), repeat_last=True)
    with pytest.raises(genai_errors.ServerError):
        generate()
    assert models.count == 3
    assert no_sleep == [4.0, 4.0]
    backoffs = spans.named("gemini.retry.backoff")
    assert [attrs(span)["retry.backoff_ms"] for span in backoffs] == [4000, 4000]


def test_retry_stops_when_budget_would_be_exceeded(
    fake_gemini, no_sleep, spans, monkeypatch
) -> None:
    monkeypatch.setattr(support_agent, "RETRY_BUDGET_MS", 1500)
    models, generate = _generate(fake_gemini, fakes.server_error(503), repeat_last=True)
    with pytest.raises(support_agent.GeminiRetryError):
        generate()
    assert models.count == 2
    assert no_sleep == [1.0]
    assert [attrs(s)["retry.backoff_ms"] for s in spans.named("gemini.retry.backoff")] == [1000]


def test_no_retry_on_client_error(fake_gemini, no_sleep, spans) -> None:
    models, generate = _generate(fake_gemini, fakes.client_error(400, "INVALID_ARGUMENT"))
    with pytest.raises(genai_errors.ClientError):
        generate()
    assert models.count == 1
    assert no_sleep == []
    assert spans.named("gemini.retry.backoff") == []
    attempt = spans.named("gemini.generate_content.attempt")[0]
    assert attempt.status.status_code == StatusCode.ERROR
    assert attrs(attempt)["http.response.status_code"] == 400


def test_429_retry_delay_beyond_budget_does_not_retry(fake_gemini, no_sleep, spans) -> None:
    models, generate = _generate(fake_gemini, fakes.quota_429(delay="22s"))
    with pytest.raises(support_agent.GeminiRetryError, match="22000ms"):
        generate()
    assert models.count == 1
    assert no_sleep == []
    assert spans.named("gemini.retry.backoff") == []


def test_429_daily_cap_does_not_retry(fake_gemini, no_sleep) -> None:
    models, generate = _generate(fake_gemini, fakes.quota_429(daily=True))
    with pytest.raises(SystemExit):
        generate()
    assert models.count == 1
    assert no_sleep == []


def test_sdk_network_errors_are_recognised() -> None:
    timeout = httpx2.ReadTimeout("slow")
    assert support_agent._retry_reason(timeout) == (None, "timeout")
    assert support_agent._retry_reason(httpx2.ConnectError("no dns")) is None
    assert isinstance(httpx2.ConnectError("no dns"), support_agent.NETWORK_ERRORS)


def test_timeout_is_retried(fake_gemini, no_sleep, spans) -> None:
    models, generate = _generate(
        fake_gemini, httpx2.ReadTimeout("slow"), fakes.text_response("ok")
    )
    assert generate().text == "ok"
    assert models.count == 2
    assert no_sleep == [1.0]
    failed = spans.named("gemini.generate_content.attempt")[0]
    assert attrs(failed)["error.type"] == "timeout"
    assert "http.response.status_code" not in attrs(failed)


def test_forced_503_switch(fake_gemini, no_sleep, spans, monkeypatch) -> None:
    monkeypatch.setattr(support_agent, "_force_503_left", 1)
    models, generate = _generate(fake_gemini, fakes.text_response("ok"))
    assert generate().text == "ok"
    assert models.count == 1  # the forced failure never reaches the client
    assert support_agent._force_503_left == 0
    attempts = spans.named("gemini.generate_content.attempt")
    assert [s.status.status_code for s in attempts] == [StatusCode.ERROR, StatusCode.OK]
    assert attrs(attempts[0])["http.response.status_code"] == 503


def test_retry_budget_resets_each_turn(fake_gemini, no_sleep, monkeypatch) -> None:
    monkeypatch.setattr(support_agent, "RETRY_BUDGET_MS", 1000)
    fake_gemini(
        fakes.server_error(503),
        fakes.text_response("one"),
        fakes.server_error(503),
        fakes.text_response("two"),
    )
    assert support_agent.run_session("s", "u", ["a", "b"], "chat") == ["one", "two"]
    assert no_sleep == [1.0, 1.0]


def test_client_is_created_with_single_sdk_attempt(monkeypatch) -> None:
    created = []

    def client(**kwargs):
        created.append(kwargs)
        return SimpleNamespace()

    monkeypatch.setattr(support_agent.genai, "Client", client)
    first = support_agent._client_or_create()
    assert support_agent._client_or_create() is first
    assert len(created) == 1
    assert created[0]["api_key"] == "test-gemini-key"
    assert created[0]["http_options"].retry_options.attempts == 1


def test_missing_gemini_key_exits(monkeypatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY")
    with pytest.raises(SystemExit, match="GEMINI_API_KEY"):
        support_agent._client_or_create()


@pytest.mark.parametrize(
    ("details", "expected"),
    [
        ([{"retryDelay": "22s"}], 22.0),
        ([{"retryDelay": {"seconds": 7}}], 7.0),
        ([{"retryDelay": "0.2s"}], 1.0),
        ([{"retryDelay": "600s"}], 90.0),
        ([{"retryDelay": "soons"}], 20.0),
        ([], 20.0),
        (None, 20.0),
    ],
)
def test_quota_wait_reads_and_clamps_the_delay(details, expected) -> None:
    assert support_agent._quota_wait(details) == expected


@pytest.mark.parametrize(("raw", "expected"), [(None, 7), ("", 7), ("  ", 7), ("abc", 7), (" 3 ", 3), ("0", 0)])
def test_env_int_falls_back_to_the_default(monkeypatch, raw, expected) -> None:
    if raw is None:
        monkeypatch.delenv("TEST_ENV_INT", raising=False)
    else:
        monkeypatch.setenv("TEST_ENV_INT", raw)
    assert support_agent._env_int("TEST_ENV_INT", 7) == expected


def test_429_daily_cap_on_final_attempt_still_exits_cleanly(fake_gemini, no_sleep) -> None:
    models, generate = _generate(
        fake_gemini,
        fakes.server_error(503),
        fakes.server_error(503),
        fakes.quota_429(daily=True),
    )
    with pytest.raises(SystemExit, match="daily cap is exhausted"):
        generate()
    assert models.count == 3
