"""Fakes shared by the tests. Nothing here talks to Gemini or Arize.

`google.genai` is imported inside the helpers, so conftest.py can import this
module before the tracer is set up.
"""

from __future__ import annotations

import email.message
import io
import json
import urllib.error
import urllib.parse
from types import SimpleNamespace
from typing import NamedTuple

import pytest


class NetworkBlocked(RuntimeError):
    """A test tried to open a real network connection."""


# --- spans -----------------------------------------------------------------


def attrs(span) -> dict:
    return dict(span.attributes or {})


class SpanLog:
    """Read-only view of the finished spans, in the order they ended."""

    def __init__(self, exporter):
        self._exporter = exporter

    def all(self) -> list:
        return list(self._exporter.get_finished_spans())

    def named(self, name: str) -> list:
        return [span for span in self.all() if span.name == name]

    def kind(self, kind: str) -> list:
        """Spans with this OpenInference kind: AGENT, LLM, TOOL, CHAIN."""
        wanted = kind.upper()
        return [
            span
            for span in self.all()
            if str(attrs(span).get("openinference.span.kind", "")).upper() == wanted
        ]

    def one(self, name: str):
        found = self.named(name)
        assert len(found) == 1, (
            f"expected one span named {name!r}, got {len(found)}: {[s.name for s in self.all()]}"
        )
        return found[0]


# --- small stand-ins -------------------------------------------------------


class Out:
    """A file-like object that keeps what was written."""

    def __init__(self):
        self.lines: list[str] = []

    def write(self, text):
        self.lines.append(text)

    def flush(self):
        pass

    def text(self) -> str:
        return "".join(self.lines)


class Clock:
    """Fake monotonic clock. sleep() advances it, so limiter loops finish."""

    def __init__(self):
        self.now = 1000.0
        self.sleeps: list[float] = []

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds


# --- Gemini ----------------------------------------------------------------


def text_response(text: str):
    from google.genai import types

    content = types.Content(role="model", parts=[types.Part(text=text)])
    return SimpleNamespace(candidates=[SimpleNamespace(content=content)], text=text)


def call_response(name: str, /, **args):
    """A model turn that asks for one tool call."""
    from google.genai import types

    content = types.Content(
        role="model",
        parts=[types.Part(function_call=types.FunctionCall(name=name, args=args))],
    )
    return SimpleNamespace(candidates=[SimpleNamespace(content=content)], text=None)


def server_error(code: int = 503):
    from google.genai import errors

    status = {500: "INTERNAL", 503: "UNAVAILABLE"}.get(code, "UNKNOWN")
    return errors.ServerError(
        code, {"error": {"code": code, "status": status, "message": "high demand"}}
    )


def client_error(code: int, status: str, details: list | None = None):
    from google.genai import errors

    error = {"code": code, "status": status, "message": status.lower()}
    if details is not None:
        error["details"] = details
    return errors.ClientError(code, {"error": error})


def quota_429(daily: bool = False, delay: str | None = "22s"):
    """A free-tier 429. `daily=True` is the daily cap, which carries no delay."""
    period = "PerDay" if daily else "PerMinute"
    details: list = [{"quotaId": f"GenerateRequests{period}PerProjectPerModel-FreeTier"}]
    if delay is not None and not daily:
        details.append({"retryDelay": delay})
    return client_error(429, "RESOURCE_EXHAUSTED", details)


class ScriptedModels:
    """Stands in for `client.models`. Each call consumes one step.

    A step is a response object (returned), an exception (raised), or a callable
    `step(model, contents, config)` whose return value is the response. Running
    out of steps fails the test, unless `repeat_last` keeps serving the last one.
    `calls` holds one dict per call (model, contents, config); `count` is its length.
    """

    def __init__(self, *steps, tracer=None, repeat_last: bool = False):
        self.steps = list(steps)
        self.tracer = tracer  # set to emit an LLM span per call, like the instrumentor
        self.repeat_last = repeat_last
        self.calls: list[dict] = []

    @property
    def count(self) -> int:
        return len(self.calls)

    def generate_content(self, model, contents, config):
        # run_turn keeps appending to `contents`, so keep what this call saw.
        seen = list(contents) if contents is not None else None
        self.calls.append({"model": model, "contents": seen, "config": config})
        index = self.count - 1
        if index >= len(self.steps):
            if not (self.repeat_last and self.steps):
                # Not an Exception subclass, so `except Exception` cannot hide it.
                pytest.fail("unexpected extra Gemini call")
            index = len(self.steps) - 1
        step = self.steps[index]
        if self.tracer is None:
            return self._play(step, model, contents, config)
        from opentelemetry.trace import Status, StatusCode

        with self.tracer.start_as_current_span(
            "GenerateContent", openinference_span_kind="llm"
        ) as span:
            response = self._play(step, model, contents, config)
            span.set_status(Status(StatusCode.OK))
            return response

    @staticmethod
    def _play(step, model, contents, config):
        if isinstance(step, BaseException):
            raise step
        if callable(step):
            return step(model, contents, config)
        return step


# --- Arize REST ------------------------------------------------------------


class Call(NamedTuple):
    method: str
    path: str  # path plus query string, without the host
    body: dict | None
    headers: email.message.Message  # lookups ignore case


class _Response:
    def __init__(self, status: int, raw: bytes):
        self.status = status
        self._raw = raw

    def read(self) -> bytes:
        return self._raw

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class ArizeHttp:
    """Replacement for `urllib.request.urlopen` that routes to canned answers.

    A payload that is a str or bytes is sent as is; anything else is JSON.
    A status of 400 or more raises HTTPError carrying the payload.
    """

    def __init__(self):
        self.calls: list[Call] = []
        self._routes: list[tuple[str, str, int, object]] = []
        self._handlers: list = []

    def add(self, method: str, path_prefix: str, status: int = 200, payload=None) -> None:
        """The longest matching prefix wins; between equals, the latest added."""
        self._routes.append((method.upper(), path_prefix, status, {} if payload is None else payload))

    def handler(self, fn) -> None:
        """`fn(method, path, body)` returns (status, payload), or None to pass.

        Handlers run before the `add` routes, latest first. A handler may raise,
        for example urllib.error.URLError.
        """
        self._handlers.append(fn)

    def urlopen(self, request, data=None, timeout=None, **kwargs):
        if isinstance(request, str):
            url, method, raw, items = request, "POST" if data else "GET", data, []
        else:
            url, method = request.full_url, request.get_method()
            raw = data if data is not None else request.data
            items = request.header_items()
        parts = urllib.parse.urlsplit(url)
        path = parts.path + (f"?{parts.query}" if parts.query else "")
        headers = email.message.Message()
        for key, value in items:
            headers[key] = value
        body = json.loads(raw) if raw else None
        self.calls.append(Call(method, path, body, headers))

        status, payload = self._answer(method, path, body)
        if isinstance(payload, bytes):
            out = payload
        elif isinstance(payload, str):
            out = payload.encode()
        else:
            out = json.dumps(payload).encode()
        if status >= 400:
            raise urllib.error.HTTPError(url, status, "fake error", headers, io.BytesIO(out))
        return _Response(status, out)

    def _answer(self, method, path, body):
        for fn in reversed(self._handlers):
            result = fn(method, path, body)
            if result is not None:
                return result
        matches = [
            route for route in self._routes if route[0] == method and path.startswith(route[1])
        ]
        if not matches:
            raise AssertionError(f"unexpected Arize request: {method} {path}")
        # max() keeps the first of equals, so search newest first.
        best = max(reversed(matches), key=lambda route: len(route[1]))
        return best[2], best[3]
