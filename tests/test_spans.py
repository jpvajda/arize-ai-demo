"""The agent loop and the span tree it emits."""

from __future__ import annotations

import inspect
from types import SimpleNamespace

import pytest
from google.genai import errors as genai_errors
from opentelemetry.trace import StatusCode

import fakes
from agent import support_agent
from agent.tools import TOOLS
from fakes import attrs


def test_turn_emits_agent_and_tool_spans(fake_gemini, spans) -> None:
    fake_gemini.lookup_then_reply()
    replies = support_agent.run_session(
        session_id="session-test",
        user_id="user-ava",
        turns=["Where is order ORD-1001?"],
        scenario="happy_path",
    )
    assert replies == ["Order ORD-1001 is delivered."]
    by_kind = {}
    for span in spans.all():
        kind = attrs(span).get("openinference.span.kind")
        by_kind.setdefault(kind, []).append(span)

    assert "AGENT" in by_kind
    assert "TOOL" in by_kind
    agent = by_kind["AGENT"][0]
    tool = by_kind["TOOL"][0]
    assert attrs(agent)["session.id"] == "session-test"
    assert attrs(agent)["user.id"] == "user-ava"
    assert "ORD-1001" in attrs(agent)["input.value"]
    assert attrs(agent)["output.value"] == "Order ORD-1001 is delivered."
    assert agent.status.status_code == StatusCode.OK
    assert attrs(tool)["tool.name"] == "lookup_order"
    assert attrs(tool)["tool.description"]
    assert attrs(tool)["tool.parameters"]
    assert "ORD-1001" in attrs(tool)["output.value"]
    assert tool.status.status_code == StatusCode.OK
    assert tool.parent.span_id == agent.context.span_id
    attempts = spans.named("gemini.generate_content.attempt")
    assert len(attempts) == 2
    assert all(attrs(span)["retry.attempt"] == 1 for span in attempts)
    assert all(span.status.status_code == StatusCode.OK for span in attempts)
    assert not spans.named("gemini.retry.backoff")


def test_tool_call_nests_under_the_llm_span(spans) -> None:
    with support_agent.tracer.start_as_current_span(
        "GenerateContent",
        openinference_span_kind="llm",
    ) as llm:
        llm_id = llm.get_span_context().span_id
    call = SimpleNamespace(name="lookup_order", args={"order_id": "ORD-ERR-9"})
    reply = support_agent._run_tool(call)
    assert "upstream order service timeout" in reply
    tool = spans.kind("TOOL")[-1]
    assert tool.parent.span_id == llm_id
    assert tool.status.status_code == StatusCode.ERROR


def test_run_one_turn_exposes_ids_and_history_rules(fake_gemini, spans) -> None:
    fake_gemini.lookup_then_reply()
    history = []
    reply = support_agent.run_one_turn("chat-test", "user-local", "chat", "Where is ORD-1001?", history)
    assert reply == "Order ORD-1001 is delivered."
    assert [m["role"] for m in history] == ["user", "assistant"]
    trace_id, span_id = support_agent.last_turn()
    agent = spans.named("run_turn")[0]
    assert span_id == f"{agent.context.span_id:016x}"
    assert trace_id == f"{agent.context.trace_id:032x}"
    assert agent.parent is None
    assert attrs(agent)["session.id"] == "chat-test"
    assert attrs(agent)["tag.tags"] == ("chat",)


def test_failed_turn_leaves_history_unchanged(fake_gemini) -> None:
    fake_gemini(fakes.client_error(400, "INVALID_ARGUMENT"))
    history = [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}]
    with pytest.raises(genai_errors.ClientError):
        support_agent.run_one_turn("s", "u", "chat", "boom", history)
    assert history == [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}]


def test_full_span_tree_matches_agents_md(fake_gemini, spans) -> None:
    fake_gemini.lookup_then_reply(emit_llm_span=True)
    support_agent.run_one_turn("s", "u", "chat", "Where is ORD-1001?", [])

    agent = spans.one("run_turn")
    attempts = spans.named("gemini.generate_content.attempt")
    llms = spans.kind("LLM")
    tool = spans.one("lookup_order")

    assert agent.parent is None
    assert spans.kind("AGENT") == [agent]
    assert len(attempts) == len(llms) == 2
    for attempt, llm in zip(attempts, llms):
        assert attrs(attempt)["openinference.span.kind"] == "CHAIN"
        assert attempt.parent.span_id == agent.context.span_id
        assert llm.parent.span_id == attempt.context.span_id
        assert attrs(attempt)["retry.attempt"] == 1
        assert attrs(attempt)["retry.max_attempts"] == 3
    # The tool hangs off the LLM span that asked for it, not off the AGENT span.
    assert attrs(tool)["openinference.span.kind"] == "TOOL"
    assert tool.parent.span_id == llms[0].context.span_id
    assert len(spans.all()) == 6
    assert {span.context.trace_id for span in spans.all()} == {agent.context.trace_id}


def test_tool_loop_stops_after_max_steps(fake_gemini, spans) -> None:
    models = fake_gemini(
        fakes.call_response("lookup_order", order_id="ORD-1001"), repeat_last=True
    )
    reply = support_agent.run_one_turn("s", "u", "chat", "loop", [])
    assert reply == "I need a specialist to finish this. I could not complete the tool loop."
    assert models.count == support_agent.MAX_TOOL_STEPS
    assert len(spans.named("lookup_order")) == support_agent.MAX_TOOL_STEPS


@pytest.mark.parametrize("text", ["", "  \n "])
def test_empty_model_text_gives_fallback_reply(fake_gemini, text) -> None:
    fake_gemini(fakes.text_response(text))
    history = []
    reply = support_agent.run_one_turn("s", "u", "chat", "hi", history)
    assert reply == "I could not produce a reply."
    assert history[-1] == {"role": "assistant", "content": reply}


def test_declarations_match_tools() -> None:
    declarations = support_agent._declarations()
    assert sorted(d.name for d in declarations) == sorted(TOOLS)
    for declaration in declarations:
        parameters = inspect.signature(TOOLS[declaration.name]).parameters
        required = [n for n, p in parameters.items() if p.default is inspect.Parameter.empty]
        assert set(declaration.parameters.properties) == set(parameters), declaration.name
        assert declaration.parameters.required == required, declaration.name
        assert declaration.description, declaration.name


def test_history_roles_are_mapped_for_gemini(fake_gemini) -> None:
    models = fake_gemini(fakes.text_response("ok"))
    history = [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}]
    support_agent.run_one_turn("s", "u", "chat", "c", history)
    sent = models.calls[0]["contents"]
    assert [(c.role, c.parts[0].text) for c in sent] == [("user", "a"), ("model", "b"), ("user", "c")]


def test_run_session_shares_session_id_and_history(fake_gemini, spans) -> None:
    models = fake_gemini(fakes.text_response("one"), fakes.text_response("two"))
    assert support_agent.run_session("sess-1", "u", ["first", "second"], "chat") == ["one", "two"]
    agents = spans.named("run_turn")
    assert [attrs(a)["session.id"] for a in agents] == ["sess-1", "sess-1"]
    assert agents[0].context.trace_id != agents[1].context.trace_id
    assert [c.parts[0].text for c in models.calls[1]["contents"]] == ["first", "one", "second"]
