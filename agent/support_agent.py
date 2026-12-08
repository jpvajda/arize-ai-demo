"""Customer-support agent loop.

Call `get_tracer()` before importing `google.genai`. Tool execution is wrapped
in `@tracer.tool` (see agent/tools.py). This module adds the AGENT span.
"""

from __future__ import annotations

import json
import os
import time

from tracing_setup import clear_last_llm, get_tracer, use_last_llm_parent

tracer = get_tracer()

from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from openinference.instrumentation import using_attributes

from agent.tools import TOOLS
from config import GEMINI_MODEL

MODEL = GEMINI_MODEL
MAX_TOOL_STEPS = 4
# Free tier for gemini-3.5-flash-lite is 15 requests per minute and 500 per day.
# 4.5s stays under the per-minute cap. Tests set this to 0.
MIN_INTERVAL_SECONDS = 4.5
_MAX_RATE_RETRIES = 4
_last_request_at = 0.0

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
        _client = genai.Client(api_key=api_key)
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


def _generate(client, contents, config):
    for attempt in range(_MAX_RATE_RETRIES + 1):
        _pace()
        try:
            return client.models.generate_content(
                model=MODEL,
                contents=contents,
                config=config,
            )
        except genai_errors.APIError as exc:
            code = getattr(exc, "code", None)
            if code == 503 and attempt < _MAX_RATE_RETRIES:
                wait = 15.0
                print(f"Gemini unavailable (503). Waiting {wait:.0f}s, then retrying.")
                time.sleep(wait)
                continue
            if code != 429 or attempt == _MAX_RATE_RETRIES:
                raise
            wait = _quota_wait(getattr(exc, "details", None))
            if wait is None:
                raise SystemExit(
                    f"Gemini free-tier daily cap is exhausted for {MODEL}. "
                    "It resets at midnight Pacific."
                ) from exc
            print(f"Gemini rate limit. Waiting {wait:.0f}s, then retrying.")
            time.sleep(wait)
    raise RuntimeError("Gemini rate-limit retries exhausted")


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
