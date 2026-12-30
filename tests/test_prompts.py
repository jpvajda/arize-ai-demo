"""Where the system prompt comes from: local by default, Prompt Hub by label."""

from __future__ import annotations

import json

import pytest

import fakes
from agent import prompts, support_agent


def test_prompt_fallback_and_metadata(fake_gemini, spans, monkeypatch) -> None:
    calls = []

    def boom(method, path, body=None, timeout=None):
        calls.append(path)
        return 500, {}

    # No label: local prompt, and the network is never touched.
    monkeypatch.delenv("ARIZE_PROMPT_LABEL", raising=False)
    prompts.reset()
    assert prompts.current(send=boom) == prompts.local() and not calls
    assert prompts.local().version == "local" and "{" not in prompts.BASELINE + prompts.CANDIDATE
    assert "escalate_to_support" in prompts.BASELINE and prompts.CANDIDATE == prompts.BASELINE

    # Label set but Arize fails: fall back to local, once per process.
    monkeypatch.setenv("ARIZE_PROMPT_LABEL", "production")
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
    fake_gemini.lookup_then_reply()
    support_agent.run_one_turn("s-p", "u", "chat", "Where is ORD-1001?", [])
    agent_span = spans.one("run_turn")
    metadata = json.loads(fakes.attrs(agent_span)["metadata"])
    assert metadata == {"scenario": "chat", "prompt_name": "support-agent-system", "prompt_version": "ver9"}

    # An explicit prompt (experiments) wins over the process prompt.
    fake_gemini.lookup_then_reply()
    support_agent.run_one_turn("s-p", "u", "experiment", "Where is ORD-1001?", [], prompts.local("candidate"))
    agent_span = spans.named("run_turn")[-1]
    assert json.loads(fakes.attrs(agent_span)["metadata"])["prompt_version"] == "local-candidate"


# --- Prompt Hub failures -----------------------------------------------------

_LISTED = {"prompts": [{"id": "pr1", "name": prompts.PROMPT_NAME}]}

FAILURES = [
    pytest.param(
        {"prompts": []},
        None,
        f"no prompt named {prompts.PROMPT_NAME}",
        id="empty-prompt-list",
    ),
    pytest.param(
        _LISTED,
        (404, {"detail": "no such label"}),
        r"label production not found \(HTTP 404\)",
        id="label-404",
    ),
    pytest.param(
        _LISTED,
        (200, {"id": "v1", "messages": [{"role": "USER", "content": "hello"}]}),
        "no system message",
        id="no-system-message",
    ),
]


@pytest.mark.parametrize("listing, label_answer, message", FAILURES)
def test_prompt_hub_problems_raise_and_current_falls_back(
    listing, label_answer, message, arize_http, monkeypatch
) -> None:
    arize_http.add("GET", "/v2/prompts?", 200, listing)
    if label_answer:
        arize_http.add("GET", "/v2/prompts/pr1/labels/production", *label_answer)

    with pytest.raises(RuntimeError, match=message):
        prompts.fetch_remote("production")

    monkeypatch.setenv("ARIZE_PROMPT_LABEL", "production")
    assert prompts.current() == prompts.local()
    assert {call.method for call in arize_http.calls} == {"GET"}
