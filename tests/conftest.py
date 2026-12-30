"""Offline test harness.

The top of this file runs before any application import, and the order matters:
fake credentials, no `.env`, no network, a local tracer provider, and only then
`tracing_setup.get_tracer()`. The application binds its tracer at import, so the
whole test process shares one provider; everything else is reset per test.
"""

from __future__ import annotations

import logging
import os
import random
import socket
import sys
import time
import urllib.request

# 1. Fake credentials. Overwrite, so real keys in the shell are never used.
os.environ.update(
    ARIZE_SPACE_ID="test-space",
    ARIZE_API_KEY="test-arize-key",
    GEMINI_API_KEY="test-gemini-key",
)

# 2. Settings from the shell that would change behaviour under test.
for _name in (
    "ARIZE_PROMPT_LABEL",
    "ARIZE_DEBUG",
    "ARIZE_COLLECTOR_ENDPOINT",
    "ARIZE_GRAPHQL_URL",
    "ARIZE_PROJECT_NAME",
    "GEMINI_RATE_LIMIT_PER_MINUTE",
    "GEMINI_RETRY_MAX_ATTEMPTS",
    "GEMINI_RETRY_BASE_MS",
    "GEMINI_RETRY_MAX_BACKOFF_MS",
    "GEMINI_RETRY_BUDGET_MS",
    "GEMINI_FORCE_503_ATTEMPTS",
    "OTEL_SDK_DISABLED",
):
    os.environ.pop(_name, None)
for _name in [name for name in os.environ if name.startswith("OPENINFERENCE_")]:
    os.environ.pop(_name)  # these can hide span inputs and outputs

# 3. Never read .env. The app does `from dotenv import load_dotenv` at import.
import dotenv


def _no_dotenv(*args, **kwargs) -> bool:
    return False


dotenv.load_dotenv = _no_dotenv

# 4. Network guard. Unix sockets stay usable.
import fakes

_real_connect = socket.socket.connect
_real_connect_ex = socket.socket.connect_ex
_AF_UNIX = getattr(socket, "AF_UNIX", None)


def _blocked(target):
    raise fakes.NetworkBlocked(f"tests are offline; blocked a connection to {target!r}")


def _guarded_connect(self, address):
    if self.family == _AF_UNIX:
        return _real_connect(self, address)
    _blocked(address)


def _guarded_connect_ex(self, address):
    if self.family == _AF_UNIX:
        return _real_connect_ex(self, address)
    _blocked(address)


socket.socket.connect = _guarded_connect
socket.socket.connect_ex = _guarded_connect_ex
socket.create_connection = lambda address, *args, **kwargs: _blocked(address)
socket.getaddrinfo = lambda host, *args, **kwargs: _blocked(host)

# 5. A local tracer provider that keeps spans in memory.
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter


class RecordingProvider(TracerProvider):
    """Counts shutdown and flush calls. shutdown() leaves the exporter running."""

    def __init__(self, *args, **kwargs):
        self.shutdown_calls = 0
        self.force_flush_calls = 0
        super().__init__(*args, **kwargs)

    def shutdown(self):
        self.shutdown_calls += 1

    def force_flush(self, timeout_millis=30000):
        self.force_flush_calls += 1
        return super().force_flush(timeout_millis)


EXPORTER = InMemorySpanExporter()
PROVIDER = RecordingProvider()
PROVIDER.add_span_processor(SimpleSpanProcessor(EXPORTER))
REGISTER_CALLS: list[dict] = []

# 6. Point Arize registration and the Gemini instrumentor at the fakes.
import arize.otel
import openinference.instrumentation.google_genai


def _fake_register(**kwargs):
    REGISTER_CALLS.append(kwargs)
    return PROVIDER


class FakeInstrumentor:
    def instrument(self, tracer_provider=None):
        return None


arize.otel.register = _fake_register
openinference.instrumentation.google_genai.GoogleGenAIInstrumentor = FakeInstrumentor

# 7. Set up tracing before anything imports google.genai.
import tracing_setup

tracing_setup.get_tracer()

import pytest



# --- autouse: a clean slate for every test ----------------------------------


@pytest.fixture(autouse=True)
def spans():
    """The spans finished during this test."""
    EXPORTER.clear()
    PROVIDER.shutdown_calls = 0
    PROVIDER.force_flush_calls = 0
    yield fakes.SpanLog(EXPORTER)


@pytest.fixture(autouse=True)
def agent_state(monkeypatch):
    """Reset the agent's module globals. The rate limiter is off by default."""
    from agent import prompts, support_agent

    for name, value in {
        "RATE_LIMIT_PER_MINUTE": 0,
        "_client": None,
        "TOOL_LISTENER": None,
        "_retry_spent_ms": 0,
        "_force_503_left": 0,
        "RETRY_MAX_ATTEMPTS": 3,
        "RETRY_BASE_MS": 1000,
        "RETRY_MAX_BACKOFF_MS": 4000,
        "RETRY_BUDGET_MS": 8000,
    }.items():
        monkeypatch.setattr(support_agent, name, value)

    def reset():
        support_agent._request_times.clear()
        support_agent._last_turn.set(None)
        prompts.reset()
        tracing_setup.clear_last_llm()

    reset()
    yield support_agent
    reset()


@pytest.fixture(autouse=True)
def agent_logger():
    """Undo logging changes, such as the handler chat.main() installs."""
    logger = logging.getLogger("agent")
    handlers, level, propagate = list(logger.handlers), logger.level, logger.propagate
    yield logger
    logger.handlers[:] = handlers
    logger.setLevel(level)
    logger.propagate = propagate


# --- opt-in ------------------------------------------------------------------


@pytest.fixture
def fake_gemini(agent_state, monkeypatch):
    """`fake_gemini(*steps, emit_llm_span=False)` installs a scripted client."""
    from types import SimpleNamespace

    def install(*steps, emit_llm_span: bool = False, repeat_last: bool = False):
        models = fakes.ScriptedModels(
            *steps,
            tracer=agent_state.tracer if emit_llm_span else None,
            repeat_last=repeat_last,
        )
        monkeypatch.setattr(agent_state, "_client", SimpleNamespace(models=models))
        return models

    def lookup_then_reply(*, emit_llm_span: bool = False):
        """First call asks for lookup_order(ORD-1001); every later call replies."""
        return install(
            fakes.call_response("lookup_order", order_id="ORD-1001"),
            fakes.text_response("Order ORD-1001 is delivered."),
            emit_llm_span=emit_llm_span,
            repeat_last=True,
        )

    install.lookup_then_reply = lookup_then_reply
    return install


@pytest.fixture
def no_sleep(monkeypatch):
    """Record sleeps instead of waiting, and fix the retry jitter at 1.0."""
    sleeps: list[float] = []
    monkeypatch.setattr(time, "sleep", sleeps.append)
    monkeypatch.setattr(random, "uniform", lambda _low, _high: 1.0)
    return sleeps


@pytest.fixture
def fake_clock(monkeypatch):
    """time.monotonic and time.sleep driven by a fakes.Clock."""
    clock = fakes.Clock()
    monkeypatch.setattr(time, "monotonic", clock.monotonic)
    monkeypatch.setattr(time, "sleep", clock.sleep)
    return clock


@pytest.fixture
def arize_http(monkeypatch):
    """A fakes.ArizeHttp in place of urllib.request.urlopen."""
    router = fakes.ArizeHttp()
    monkeypatch.setattr(urllib.request, "urlopen", router.urlopen)
    return router


@pytest.fixture
def run_main(monkeypatch):
    """`run_main(module, *argv)` calls module.main() with that command line."""

    def run(module, *argv: str):
        monkeypatch.setattr(sys, "argv", [f"{module.__name__}.py", *argv])
        return module.main()

    return run


@pytest.fixture
def out():
    return fakes.Out()


@pytest.fixture
def register_calls():
    """kwargs of every arize.otel.register call; the first is the session's own."""
    return REGISTER_CALLS


@pytest.fixture
def provider():
    """The test tracer provider, with shutdown_calls and force_flush_calls."""
    return PROVIDER
