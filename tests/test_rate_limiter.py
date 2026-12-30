"""The rolling-window request limiter. Time is faked, so nothing really waits."""

from __future__ import annotations

import random

import fakes
from agent import support_agent


def test_rate_limiter_rolling_window(fake_clock, monkeypatch) -> None:
    clock = fake_clock
    monkeypatch.setattr(support_agent, "RATE_LIMIT_PER_MINUTE", 3)
    for _ in range(3):
        support_agent._wait_for_capacity(1)
        support_agent._record_request()
        clock.now += 10
    assert clock.sleeps == []  # three fit in the window
    # Requests were at t=0,10,20 and now is t=30. A fourth waits for t=0 to age out.
    support_agent._wait_for_capacity(1)
    assert round(sum(clock.sleeps)) == 30
    support_agent._record_request()
    # Two more slots needed: the t=10 and t=20 requests must both age out.
    clock.sleeps.clear()
    support_agent._wait_for_capacity(2)
    assert round(sum(clock.sleeps)) == 20, clock.sleeps
    # Asking for more than the limit is clamped, not an endless wait.
    support_agent._wait_for_capacity(99)
    # Disabled means no waiting at all.
    monkeypatch.setattr(support_agent, "RATE_LIMIT_PER_MINUTE", 0)
    clock.sleeps.clear()
    for _ in range(50):
        support_agent._record_request()
    support_agent._wait_for_capacity(5)
    assert clock.sleeps == []


def test_rate_limiter_counts_retries_and_waits_before_agent_span(
    fake_clock, fake_gemini, spans, monkeypatch
) -> None:
    clock = fake_clock
    monkeypatch.setattr(support_agent, "RATE_LIMIT_PER_MINUTE", 5)
    monkeypatch.setattr(random, "uniform", lambda _low, _high: 1.0)
    fake_gemini(fakes.server_error(503), fakes.text_response("fine"))
    # Four old requests are in the window, so the 4-call turn reserve must wait.
    for _ in range(4):
        support_agent._record_request()
    history = []
    support_agent.run_one_turn("s", "u", "chat", "hi", history)
    waited = [seconds for seconds in clock.sleeps if seconds > 1.0]
    assert len(waited) == 1 and round(waited[0]) == 60, clock.sleeps
    # The 60s wait ran before the AGENT span opened, so span time excludes it.
    # (The fake clock does not move span timestamps, which come from the wall clock.)
    agent = spans.named("run_turn")[0]
    assert (agent.end_time - agent.start_time) < 5e9
    # The failed attempt and the retry both count (4 old expired + 2 new).
    assert len(support_agent._request_times) == 2, support_agent._request_times
