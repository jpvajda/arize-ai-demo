"""Tracing registration, and checks that the test harness itself is offline."""

from __future__ import annotations

import os
import socket
import urllib.request

import arize.otel
import dotenv
import pytest
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider

import tracing_setup
from fakes import NetworkBlocked


@pytest.fixture
def fresh_setup(monkeypatch):
    """Let get_tracer() configure again. Returns the register kwargs it used."""
    calls: list[dict] = []

    def register(**kwargs):
        calls.append(kwargs)
        return TracerProvider()

    monkeypatch.setattr(arize.otel, "register", register)
    monkeypatch.setattr(tracing_setup, "_tracer", None)
    monkeypatch.setattr(tracing_setup, "_provider", None)
    return calls


def test_register_arguments_at_session_start(register_calls) -> None:
    assert register_calls[0] == {
        "project_name": "support-agent",
        "batch": True,
        "log_to_console": False,
    }


def test_get_tracer_configures_only_once(register_calls) -> None:
    before = len(register_calls)
    assert tracing_setup.get_tracer() is tracing_setup.get_tracer()
    assert len(register_calls) == before


def test_debug_turns_off_batching_and_logs_spans(fresh_setup, monkeypatch) -> None:
    monkeypatch.setenv("ARIZE_DEBUG", "1")
    tracing_setup.get_tracer()
    assert fresh_setup[0]["batch"] is False
    assert fresh_setup[0]["log_to_console"] is True


def test_collector_endpoint_is_passed_through(fresh_setup, monkeypatch) -> None:
    monkeypatch.setenv("ARIZE_COLLECTOR_ENDPOINT", "https://collector.example.test/v1")
    tracing_setup.get_tracer()
    assert fresh_setup[0]["endpoint"] == "https://collector.example.test/v1"


@pytest.mark.parametrize("value", [None, "   "])
def test_missing_space_id_exits_naming_the_variable(fresh_setup, monkeypatch, value) -> None:
    if value is None:
        monkeypatch.delenv("ARIZE_SPACE_ID")
    else:
        monkeypatch.setenv("ARIZE_SPACE_ID", value)
    with pytest.raises(SystemExit) as stop:
        tracing_setup.get_tracer()
    message = str(stop.value)
    assert "ARIZE_SPACE_ID" in message
    assert "test-arize-key" not in message and "test-gemini-key" not in message
    assert fresh_setup == []


def test_last_llm_parent_is_a_no_op_without_an_llm_span() -> None:
    tracing_setup.clear_last_llm()
    with tracing_setup.get_tracer().start_as_current_span(
        "outer", openinference_span_kind="chain"
    ) as outer:
        with tracing_setup.use_last_llm_parent():
            current = trace.get_current_span().get_span_context()
        assert current == outer.get_span_context()


def test_harness_uses_fake_keys() -> None:
    assert os.environ["ARIZE_SPACE_ID"] == "test-space"
    assert os.environ["ARIZE_API_KEY"] == "test-arize-key"
    assert os.environ["GEMINI_API_KEY"] == "test-gemini-key"


def test_harness_never_loads_dotenv(tmp_path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("HARNESS_DOTENV_PROBE=loaded\n")
    assert dotenv.load_dotenv(env_file) is False
    assert tracing_setup.load_dotenv is dotenv.load_dotenv
    assert "HARNESS_DOTENV_PROBE" not in os.environ


def test_harness_blocks_the_network() -> None:
    with pytest.raises(NetworkBlocked):
        socket.getaddrinfo("api.arize.com", 443)
    with pytest.raises(NetworkBlocked):
        socket.create_connection(("192.0.2.1", 443), timeout=1)
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        with pytest.raises(NetworkBlocked):
            sock.connect(("192.0.2.1", 443))
        with pytest.raises(NetworkBlocked):
            sock.connect_ex(("192.0.2.1", 443))
    with pytest.raises(NetworkBlocked):
        urllib.request.urlopen("https://api.arize.com/v2/projects", timeout=1)


def test_harness_uses_the_test_provider(provider, spans) -> None:
    assert tracing_setup.get_provider() is provider
    with tracing_setup.get_tracer().start_as_current_span(
        "probe", openinference_span_kind="chain"
    ):
        pass
    assert spans.one("probe")
    tracing_setup.shutdown()
    assert provider.shutdown_calls == 1 and provider.force_flush_calls == 1
    with tracing_setup.get_tracer().start_as_current_span(
        "after-shutdown", openinference_span_kind="chain"
    ):
        pass
    assert spans.one("after-shutdown")
