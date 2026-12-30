"""The other scripts a person runs: simulate_traffic.py and first_trace.py."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

import fakes
import first_trace
import simulate_traffic
from config import GEMINI_MODEL


def _scenarios(mode: str, count: int) -> list[str]:
    return [persona["scenario"] for persona in simulate_traffic._pick(mode, count)]


def test_normal_mode_cycles_through_every_persona() -> None:
    everyone = [persona["scenario"] for persona in simulate_traffic.PERSONAS]

    assert _scenarios("normal", len(everyone) + 2) == everyone + everyone[:2]


def test_bad_day_mode_only_runs_the_failing_personas() -> None:
    assert _scenarios("bad-day", 5) == [
        "slow_tool",
        "tool_error",
        "slow_tool",
        "tool_error",
        "slow_tool",
    ]


def test_simulate_traffic_runs_sessions_and_flushes(
    fake_gemini, run_main, provider, spans, capsys
) -> None:
    models = fake_gemini(fakes.text_response("Done."), repeat_last=True)
    personas = simulate_traffic.PERSONAS[:2]
    turns = sum(len(persona["turns"]) for persona in personas)

    run_main(simulate_traffic, "--count", "2", "--sleep", "0")

    output = capsys.readouterr().out
    assert "mode=normal sessions=2" in output
    assert "[2/2] slow_tool session=slow_tool-" in output
    assert "Flushed." in output
    assert models.count == turns
    agent_spans = spans.named("run_turn")
    assert len(agent_spans) == turns
    assert len({fakes.attrs(span)["session.id"] for span in agent_spans}) == 2
    assert provider.force_flush_calls == 1


def test_simulate_traffic_rejects_a_zero_count(fake_gemini, run_main) -> None:
    models = fake_gemini()

    with pytest.raises(SystemExit, match="--count must be at least 1"):
        run_main(simulate_traffic, "--count", "0")

    assert models.count == 0


def test_first_trace_prints_the_reply_and_flushes(monkeypatch, provider, capsys) -> None:
    requests = []

    def client(api_key):
        assert api_key == "test-gemini-key"

        def generate_content(model, contents):
            requests.append(model)
            return SimpleNamespace(text="The support agent is online.")

        return SimpleNamespace(models=SimpleNamespace(generate_content=generate_content))

    monkeypatch.setattr(first_trace.genai, "Client", client)

    first_trace.main()

    output = capsys.readouterr().out
    assert "The support agent is online." in output and "Flushed." in output
    assert requests == [GEMINI_MODEL]
    assert provider.force_flush_calls == 1


def test_first_trace_without_a_key_exits_before_calling_gemini(monkeypatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY")
    monkeypatch.setattr(
        first_trace.genai, "Client", lambda **kwargs: pytest.fail("client was created")
    )

    with pytest.raises(SystemExit, match="Missing GEMINI_API_KEY"):
        first_trace.main()
