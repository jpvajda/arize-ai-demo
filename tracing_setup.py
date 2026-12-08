"""Register Arize AX and instrument the Google GenAI SDK.

Import and call `get_tracer()` before any `google.genai` import. The
instrumentor only sees clients created after it is installed.

Credentials come from the environment or `.env` in this directory.
This module never prints secret values.

The collector defaults to the US Arize endpoint inside `arize-otel`.
Set `ARIZE_COLLECTOR_ENDPOINT` for EU or Canada. See `.env.example`.
"""

from __future__ import annotations

import os
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

from dotenv import load_dotenv
from opentelemetry import context as otel_context
from opentelemetry import trace
from opentelemetry.sdk.trace import SpanProcessor
from opentelemetry.trace import NonRecordingSpan

from config import PROJECT_NAME

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")

_provider = None
_tracer = None
_last_llm: ContextVar[trace.SpanContext | None] = ContextVar("last_llm_span", default=None)


class _RememberLlmSpan(SpanProcessor):
    """Keep the latest finished LLM span so the next tool call can nest under it.

    The Gemini instrumentor ends the LLM span before this process runs the tool.
    OpenTelemetry still accepts that span as a parent, which is what the trace
    tree in Arize needs: AGENT, then LLM, then TOOL.
    """

    def on_start(self, span, parent_context=None):
        return None

    def on_end(self, span):
        kind = str((span.attributes or {}).get("openinference.span.kind", ""))
        if kind.upper() != "LLM":
            return
        span_context = span.context
        if span_context is not None and span_context.is_valid:
            _last_llm.set(span_context)

    def shutdown(self):
        return None

    def force_flush(self, timeout_millis=30000):
        return True


def clear_last_llm() -> None:
    _last_llm.set(None)


@contextmanager
def use_last_llm_parent():
    """Make the tool span a child of the LLM call that requested the tool."""
    span_context = _last_llm.get()
    if span_context is None or not span_context.is_valid:
        yield
        return
    token = otel_context.attach(trace.set_span_in_context(NonRecordingSpan(span_context)))
    try:
        yield
    finally:
        otel_context.detach(token)


def _require(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        raise SystemExit(
            f"Missing {name}. Copy .env.example to .env and set it in your terminal. "
            "Do not paste the value into chat."
        )
    return value


def get_tracer():
    """Return the process-wide OpenInference tracer, configuring export once."""
    global _provider, _tracer
    if _tracer is not None:
        return _tracer

    from arize.otel import register
    from openinference.instrumentation import OITracer, TraceConfig
    from openinference.instrumentation.google_genai import GoogleGenAIInstrumentor

    _require("ARIZE_SPACE_ID")
    _require("ARIZE_API_KEY")

    debug = os.environ.get("ARIZE_DEBUG", "").strip().lower() in {"1", "true", "yes"}
    endpoint = os.environ.get("ARIZE_COLLECTOR_ENDPOINT", "").strip()

    kwargs = {
        "project_name": PROJECT_NAME,
        "batch": not debug,
        "log_to_console": debug,
    }
    if endpoint:
        kwargs["endpoint"] = endpoint

    _provider = register(**kwargs)
    _provider.add_span_processor(_RememberLlmSpan())
    GoogleGenAIInstrumentor().instrument(tracer_provider=_provider)
    _tracer = OITracer(_provider.get_tracer("support-agent"), config=TraceConfig())
    return _tracer


def get_provider():
    get_tracer()
    return _provider


def shutdown() -> None:
    """Flush and close the exporter. Call once, at process exit."""
    provider = _provider
    if provider is None:
        return
    provider.force_flush(timeout_millis=30_000)
    provider.shutdown()
