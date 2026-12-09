"""Customer-support agent loop.

Call `get_tracer()` before importing `google.genai`. Tool execution is wrapped
in `@tracer.tool` (see agent/tools.py). This module adds the AGENT span.
"""

from __future__ import annotations

import json
import logging
import os
import random
import time

from opentelemetry import trace as otel_trace

from tracing_setup import clear_last_llm, get_tracer, use_last_llm_parent

tracer = get_tracer()

from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from openinference.instrumentation import using_attributes

from agent.tools import TOOLS
from config import GEMINI_MODEL

logger = logging.getLogger("agent")

MODEL = GEMINI_MODEL
MAX_TOOL_STEPS = 4
# Free tier for gemini-3.5-flash-lite is 15 requests per minute and 500 per day.
# 4.5s stays under the per-minute cap. Tests set this to 0.
MIN_INTERVAL_SECONDS = 4.5
_last_request_at = 0.0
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

SYSTEM_PROMPT = (
    "You are a customer support agent for Northwind Outfitters. "
    "Use lookup_order, issue_refund, and search_kb. "
    "Never invent an order id. If the customer does not give one, ask for it. "
    "Call lookup_order before you issue a refund. "
    "Refunds succeed only when the order total is 75 USD or less. "
    "If a tool returns an error or not_found, say so. Do not invent a status or a refund. "
    "Keep replies under 80 words."
)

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


def _pace() -> None:
    global _last_request_at
    if MIN_INTERVAL_SECONDS > 0 and _last_request_at:
        wait = MIN_INTERVAL_SECONDS - (time.monotonic() - _last_request_at)
        if wait > 0:
            time.sleep(wait)
    _last_request_at = time.monotonic()


def _is_timeout(exc: BaseException) -> bool:
    if isinstance(exc, TimeoutError):
        return True
    try:
        import httpx
    except ImportError:
        return False
    return isinstance(exc, httpx.TimeoutException)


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


def _next_wait_ms(attempt: int, exc: BaseException, status_code: int | None) -> int:
    """Milliseconds to sleep, or raise when the wait does not fit the budget."""
    wait_ms = _backoff_ms(attempt)
    if status_code == 429:
        quota_s = _quota_wait(getattr(exc, "details", None))
        if quota_s is None:
            raise SystemExit(
                f"Gemini free-tier daily cap is exhausted for {MODEL}. "
                "It resets at midnight Pacific."
            ) from exc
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
    global _retry_spent_ms, _last_request_at
    for attempt in range(1, RETRY_MAX_ATTEMPTS + 1):
        if attempt == 1:
            _pace()
        else:
            _last_request_at = time.monotonic()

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
                if _retry_reason(exc) is None or attempt >= RETRY_MAX_ATTEMPTS:
                    to_raise = exc
                else:
                    try:
                        wait_ms = _next_wait_ms(attempt, exc, status_code)
                    except (GeminiRetryError, SystemExit) as stop:
                        to_raise = stop
                    else:
                        _log_retry(attempt, status_code, error_type, wait_ms)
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


def _run_tool(call) -> str:
    fn = TOOLS.get(call.name)
    if fn is None:
        return f'{{"status": "error", "message": "unknown tool {call.name}"}}'
    try:
        with use_last_llm_parent():
            result = fn(**_call_args(call))
    except Exception as exc:
        # The TOOL span is already ERROR. Feed the failure back to the model.
        result = json.dumps({"status": "error", "message": str(exc)})
    return result if isinstance(result, str) else str(result)


@tracer.agent
def run_turn(user_message: str, history: list[dict]) -> str:
    """One customer turn. May call tools, then returns the reply."""
    global _retry_spent_ms
    _retry_spent_ms = 0
    clear_last_llm()
    client = _client_or_create()
    contents = _history_to_contents(history)
    contents.append(types.Content(role="user", parts=[types.Part(text=user_message)]))
    config = types.GenerateContentConfig(
        system_instruction=SYSTEM_PROMPT,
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


def run_session(
    session_id: str,
    user_id: str,
    turns: list[str],
    scenario: str,
) -> list[str]:
    """Run every turn under one session.id so Arize groups the conversation."""
    history: list[dict] = []
    replies: list[str] = []
    for turn in turns:
        with using_attributes(
            session_id=session_id,
            user_id=user_id,
            metadata={"scenario": scenario},
            tags=[scenario],
        ):
            reply = run_turn(turn, history)
        history.append({"role": "user", "content": turn})
        history.append({"role": "assistant", "content": reply})
        replies.append(reply)
    return replies
