"""Customer-support agent loop.

Call `get_tracer()` before importing `google.genai`. Tool execution is wrapped
in `@tracer.tool` (see agent/tools.py). This module adds the AGENT span.
"""

from __future__ import annotations

import importlib
import json
import logging
import os
import random
import time
from collections import deque
from contextvars import ContextVar

from opentelemetry import trace as otel_trace

from tracing_setup import clear_last_llm, get_tracer, use_last_llm_parent

tracer = get_tracer()

from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from openinference.instrumentation import using_attributes

from agent import prompts
from agent.tools import TOOLS
from config import GEMINI_MODEL

logger = logging.getLogger("agent")

MODEL = GEMINI_MODEL
MAX_TOOL_STEPS = 5
_retry_spent_ms = 0

# 429, 500, 503, and timeouts. Other 4xx codes are not retried.
_RETRYABLE_STATUS_CODES = frozenset({429, 500, 503})


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


# Free tier for gemini-3.5-flash-lite is 15 requests per minute and 500 per day.
# Stay at 14 in any rolling 60s window. 0 disables the limiter (tests do this).
RATE_LIMIT_PER_MINUTE = _env_int("GEMINI_RATE_LIMIT_PER_MINUTE", 14)
RATE_WINDOW_SECONDS = 60.0
# An escalation turn can be four calls: lookup, refund attempt or search, escalate, reply.
# Wait for that much room before the AGENT span opens so the wait is not counted as
# turn latency. Extra calls and retries are covered by the in-turn fallback check.
TURN_RESERVE = 4
_request_times: deque[float] = deque()
# Called as listener(name, args, ok, status) after each tool call. The chat REPL uses
# it to print a line per call. It adds no spans or attributes.
TOOL_LISTENER = None
_last_turn: ContextVar[tuple[str, str] | None] = ContextVar("last_turn", default=None)
# The prompt for the turn in progress. run_one_turn sets it; run_turn reads it.
_active_prompt: ContextVar[prompts.Prompt | None] = ContextVar("active_prompt", default=None)

# One retry layer. 3 attempts, 1s base that doubles, 4s cap, 8s budget per turn.
# The SDK client is pinned to a single attempt so it cannot stack on this loop.
RETRY_MAX_ATTEMPTS = _env_int("GEMINI_RETRY_MAX_ATTEMPTS", 3)
RETRY_BASE_MS = _env_int("GEMINI_RETRY_BASE_MS", 1000)
RETRY_MAX_BACKOFF_MS = _env_int("GEMINI_RETRY_MAX_BACKOFF_MS", 4000)
RETRY_BUDGET_MS = _env_int("GEMINI_RETRY_BUDGET_MS", 8000)
# Test switch. First N GenerateContent attempts in this process fail with a synthetic 503.
FORCE_503_ATTEMPTS = _env_int("GEMINI_FORCE_503_ATTEMPTS", 0)
_force_503_left = FORCE_503_ATTEMPTS


class GeminiRetryError(RuntimeError):
    """The next retry wait would exceed the per-turn retry budget."""

_client = None


def _client_or_create():
    global _client
    if _client is None:
        api_key = os.environ.get("GEMINI_API_KEY", "").strip()
        if not api_key:
            raise SystemExit(
                "Missing GEMINI_API_KEY. Set it in .env. Do not paste the value into chat."
            )
        # attempts=1 disables SDK retries so they cannot stack on this loop.
        _client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(
                retry_options=types.HttpRetryOptions(attempts=1),
            ),
        )
    return _client


def _declarations() -> list[types.FunctionDeclaration]:
    return [
        types.FunctionDeclaration(
            name="lookup_order",
            description=TOOLS["lookup_order"].__doc__ or "",
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "order_id": types.Schema(
                        type=types.Type.STRING,
                        description="Order id, for example ORD-1001",
                    )
                },
                required=["order_id"],
            ),
        ),
        types.FunctionDeclaration(
            name="issue_refund",
            description=TOOLS["issue_refund"].__doc__ or "",
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "order_id": types.Schema(type=types.Type.STRING),
                    "reason": types.Schema(type=types.Type.STRING),
                },
                required=["order_id", "reason"],
            ),
        ),
        types.FunctionDeclaration(
            name="search_kb",
            description=TOOLS["search_kb"].__doc__ or "",
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "query": types.Schema(type=types.Type.STRING),
                },
                required=["query"],
            ),
        ),
        types.FunctionDeclaration(
            name="escalate_to_support",
            description=TOOLS["escalate_to_support"].__doc__ or "",
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "order_id": types.Schema(type=types.Type.STRING),
                    "reason": types.Schema(type=types.Type.STRING),
                },
                required=["order_id", "reason"],
            ),
        ),
    ]


def _history_to_contents(history: list[dict]) -> list[types.Content]:
    contents: list[types.Content] = []
    for message in history:
        role = "model" if message["role"] == "assistant" else "user"
        contents.append(
            types.Content(role=role, parts=[types.Part(text=message["content"])])
        )
    return contents


def _calls(response):
    calls = []
    candidates = getattr(response, "candidates", None) or []
    if not candidates or not candidates[0].content or not candidates[0].content.parts:
        return calls
    for part in candidates[0].content.parts:
        call = getattr(part, "function_call", None)
        if call and getattr(call, "name", None):
            calls.append(call)
    return calls


def _call_args(call) -> dict:
    raw = getattr(call, "args", None) or {}
    return {key: raw[key] for key in raw}


def _walk(value):
    if isinstance(value, dict):
        yield value
        for child in value.values():
            yield from _walk(child)
    elif isinstance(value, list):
        for child in value:
            yield from _walk(child)


def _quota_wait(details) -> float | None:
    """Seconds to wait after a 429. None means the daily cap, so do not retry."""
    daily = False
    delay = None
    for node in _walk(details):
        if "PerDay" in str(node.get("quotaId", "")):
            daily = True
        raw = node.get("retryDelay")
        if isinstance(raw, str) and raw.endswith("s"):
            try:
                delay = float(raw[:-1])
            except ValueError:
                pass
        elif isinstance(raw, dict) and "seconds" in raw:
            delay = float(raw["seconds"])
    if daily:
        return None
    if delay is None:
        return 20.0
    return min(max(delay, 1.0), 90.0)


def _wait_for_capacity(needed: int) -> float:
    """Sleep until `needed` more requests fit in the rolling window. Returns seconds waited."""
    limit = RATE_LIMIT_PER_MINUTE
    if limit <= 0:
        return 0.0
    needed = min(needed, limit)
    waited = 0.0
    while True:
        now = time.monotonic()
        while _request_times and now - _request_times[0] >= RATE_WINDOW_SECONDS:
            _request_times.popleft()
        overflow = len(_request_times) + needed - limit
        if overflow <= 0:
            return waited
        # The request at index overflow-1 must age out before there is room.
        wait = _request_times[overflow - 1] + RATE_WINDOW_SECONDS - now
        if wait > 1.0:
            logger.info(
                "rate limit: waiting %.0fs (%d requests in the last %.0fs, limit %d)",
                wait,
                len(_request_times),
                RATE_WINDOW_SECONDS,
                limit,
            )
        wait = max(wait, 0.01)
        time.sleep(wait)
        waited += wait


def wait_for_turn_capacity() -> float:
    """Call before a turn, outside the AGENT span."""
    return _wait_for_capacity(TURN_RESERVE)


def _record_request() -> None:
    _request_times.append(time.monotonic())


def last_turn() -> tuple[str, str] | None:
    """(trace_id, span_id) as hex for the most recent run_turn in this context."""
    return _last_turn.get()


def _http_modules() -> list:
    """google-genai 3.x sends through httpx2. Older versions use httpx."""
    found = []
    for name in ("httpx2", "httpx"):
        try:
            found.append(importlib.import_module(name))
        except ImportError:
            pass
    return found


_HTTP_MODULES = _http_modules()
_TIMEOUTS = (TimeoutError, *(module.TimeoutException for module in _HTTP_MODULES))
# No response from Gemini: timeouts, DNS failures, dropped connections.
NETWORK_ERRORS = (*_TIMEOUTS, *(module.TransportError for module in _HTTP_MODULES))


def _is_timeout(exc: BaseException) -> bool:
    return isinstance(exc, _TIMEOUTS)


def _failure_attrs(exc: BaseException) -> tuple[int | None, str]:
    if isinstance(exc, genai_errors.APIError):
        code = getattr(exc, "code", None)
        error_type = getattr(exc, "status", None) or type(exc).__name__
        return (code if isinstance(code, int) else None, str(error_type))
    if _is_timeout(exc):
        return (None, "timeout")
    return (None, type(exc).__name__)


def _retry_reason(exc: BaseException) -> tuple[int | None, str] | None:
    """(status_code, error_type) when the error is retryable, else None."""
    if isinstance(exc, genai_errors.APIError):
        code = getattr(exc, "code", None)
        if code in _RETRYABLE_STATUS_CODES:
            return _failure_attrs(exc)
        return None
    if _is_timeout(exc):
        return (None, "timeout")
    return None


def _backoff_ms(attempt: int) -> int:
    """Jittered exponential wait for a failed attempt. Never above the cap."""
    growth = RETRY_BASE_MS * (2 ** (attempt - 1))
    capped = min(RETRY_MAX_BACKOFF_MS, growth)
    return int(capped * random.uniform(0.5, 1.0))


def _exit_if_daily_cap(exc: BaseException, status_code: int | None) -> None:
    """Raise a plain-language SystemExit when a 429 means the daily cap."""
    if status_code == 429 and _quota_wait(getattr(exc, "details", None)) is None:
        raise SystemExit(
            f"Gemini free-tier daily cap is exhausted for {MODEL}. "
            "It resets at midnight Pacific."
        ) from exc


def _next_wait_ms(attempt: int, exc: BaseException, status_code: int | None) -> int:
    """Milliseconds to sleep, or raise when the wait does not fit the budget."""
    wait_ms = _backoff_ms(attempt)
    if status_code == 429:
        _exit_if_daily_cap(exc, status_code)
        quota_s = _quota_wait(getattr(exc, "details", None))
        wait_ms = max(wait_ms, int(round(quota_s * 1000)))
    remaining = RETRY_BUDGET_MS - _retry_spent_ms
    if wait_ms > remaining:
        raise GeminiRetryError(
            f"Gemini retry budget exhausted after attempt {attempt}/{RETRY_MAX_ATTEMPTS}: "
            f"next wait {wait_ms}ms exceeds remaining {remaining}ms."
        ) from exc
    return wait_ms


def _mark_attempt_failed(
    span, exc: BaseException, status_code: int | None, error_type: str
) -> None:
    span.set_attribute("error.type", error_type)
    if status_code is not None:
        span.set_attribute("http.response.status_code", status_code)
    span.record_exception(exc)
    detail = error_type if status_code is None else f"{status_code} {error_type}"
    span.set_status(otel_trace.Status(otel_trace.StatusCode.ERROR, detail))


def _log_retry(attempt: int, status_code: int | None, error_type: str, wait_ms: int) -> None:
    current = otel_trace.get_current_span().get_span_context()
    trace_id = current.trace_id if current is not None and current.is_valid else 0
    logger.info(
        "gemini retry: attempt %d/%d failed status=%s error=%s backoff_ms=%d trace_id=%032x",
        attempt,
        RETRY_MAX_ATTEMPTS,
        status_code if status_code is not None else "-",
        error_type,
        wait_ms,
        trace_id,
    )


def _consume_forced_503() -> None:
    global _force_503_left
    if _force_503_left <= 0:
        return
    _force_503_left -= 1
    raise genai_errors.ServerError(
        503,
        {
            "error": {
                "code": 503,
                "status": "UNAVAILABLE",
                "message": "forced 503 for retry tracing",
            }
        },
    )


def _generate(client, contents, config):
    global _retry_spent_ms
    for attempt in range(1, RETRY_MAX_ATTEMPTS + 1):
        # Fallback only. Normally wait_for_turn_capacity already made room.
        _wait_for_capacity(1)
        _record_request()

        to_raise: BaseException | None = None
        wait_ms: int | None = None
        with tracer.start_as_current_span(
            "gemini.generate_content.attempt",
            openinference_span_kind="chain",
        ) as span:
            span.set_attribute("retry.attempt", attempt)
            span.set_attribute("retry.max_attempts", RETRY_MAX_ATTEMPTS)
            try:
                _consume_forced_503()
                response = client.models.generate_content(
                    model=MODEL,
                    contents=contents,
                    config=config,
                )
                span.set_status(otel_trace.Status(otel_trace.StatusCode.OK))
                return response
            except Exception as exc:
                status_code, error_type = _failure_attrs(exc)
                _mark_attempt_failed(span, exc, status_code, error_type)
                try:
                    # Checked first, so the last attempt reports the cap too.
                    _exit_if_daily_cap(exc, status_code)
                    if _retry_reason(exc) is None or attempt >= RETRY_MAX_ATTEMPTS:
                        to_raise = exc
                    else:
                        wait_ms = _next_wait_ms(attempt, exc, status_code)
                        _log_retry(attempt, status_code, error_type, wait_ms)
                except (GeminiRetryError, SystemExit) as stop:
                    to_raise = stop
        if to_raise is not None:
            raise to_raise
        assert wait_ms is not None
        _retry_spent_ms += wait_ms
        with tracer.start_as_current_span(
            "gemini.retry.backoff",
            openinference_span_kind="chain",
        ) as backoff:
            backoff.set_attribute("retry.backoff_ms", wait_ms)
            time.sleep(wait_ms / 1000.0)
    raise RuntimeError("Gemini retries exhausted")


def _notify_tool(name: str, args: dict, ok: bool, result: str) -> None:
    if TOOL_LISTENER is None:
        return
    try:
        status = json.loads(result).get("status")
    except (ValueError, AttributeError):
        status = None
    TOOL_LISTENER(name, args, ok, status)


def _run_tool(call) -> str:
    fn = TOOLS.get(call.name)
    args = _call_args(call)
    if fn is None:
        result = f'{{"status": "error", "message": "unknown tool {call.name}"}}'
        _notify_tool(call.name, args, False, result)
        return result
    ok = True
    try:
        with use_last_llm_parent():
            result = fn(**args)
    except Exception as exc:
        # The TOOL span is already ERROR. Feed the failure back to the model.
        ok = False
        result = json.dumps({"status": "error", "message": str(exc)})
    result = result if isinstance(result, str) else str(result)
    _notify_tool(call.name, args, ok, result)
    return result


@tracer.agent
def run_turn(user_message: str, history: list[dict]) -> str:
    """One customer turn. May call tools, then returns the reply."""
    global _retry_spent_ms
    _retry_spent_ms = 0
    clear_last_llm()
    ctx = otel_trace.get_current_span().get_span_context()
    if ctx is not None and ctx.is_valid:
        _last_turn.set((f"{ctx.trace_id:032x}", f"{ctx.span_id:016x}"))
    client = _client_or_create()
    contents = _history_to_contents(history)
    contents.append(types.Content(role="user", parts=[types.Part(text=user_message)]))
    prompt = _active_prompt.get() or prompts.current()
    config = types.GenerateContentConfig(
        system_instruction=prompt.text,
        tools=[types.Tool(function_declarations=_declarations())],
        temperature=0.2,
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
    )

    final = ""
    for _ in range(MAX_TOOL_STEPS):
        response = _generate(client, contents, config)
        calls = _calls(response)
        if not calls:
            final = (response.text or "").strip()
            break
        contents.append(response.candidates[0].content)
        parts = []
        for call in calls:
            parts.append(
                types.Part.from_function_response(
                    name=call.name,
                    response={"result": _run_tool(call)},
                )
            )
        contents.append(types.Content(role="user", parts=parts))
    else:
        final = final or "I need a specialist to finish this. I could not complete the tool loop."

    return final or "I could not produce a reply."


def run_one_turn(
    session_id: str,
    user_id: str,
    scenario: str,
    message: str,
    history: list[dict],
    prompt: prompts.Prompt | None = None,
) -> str:
    """One turn under session attributes. Appends to history only after a reply.

    The rate-limit wait happens here, before the AGENT span opens. A turn that
    raises leaves history unchanged. Read `last_turn()` afterward for the ids.
    `prompt` overrides the process prompt (experiments use it). The prompt name
    and version go on every span of the turn as metadata.
    """
    prompt = prompt or prompts.current()  # may take up to ~3s once, outside the AGENT span
    wait_for_turn_capacity()
    _last_turn.set(None)
    token = _active_prompt.set(prompt)
    try:
        with using_attributes(
            session_id=session_id,
            user_id=user_id,
            metadata={
                "scenario": scenario,
                "prompt_name": prompt.name,
                "prompt_version": prompt.version,
            },
            tags=[scenario],
        ):
            reply = run_turn(message, history)
    finally:
        _active_prompt.reset(token)
    history.append({"role": "user", "content": message})
    history.append({"role": "assistant", "content": reply})
    return reply


def run_session(
    session_id: str,
    user_id: str,
    turns: list[str],
    scenario: str,
) -> list[str]:
    """Run every turn under one session.id so Arize groups the conversation."""
    history: list[dict] = []
    return [
        run_one_turn(session_id, user_id, scenario, turn, history) for turn in turns
    ]
