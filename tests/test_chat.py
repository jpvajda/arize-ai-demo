"""Terminal chat: slash commands, tool lines, failed turns, feedback wording."""

from __future__ import annotations

import chat
import fakes
from agent import support_agent
from observe import feedback


def test_chat_commands_and_failed_turn(fake_gemini, out) -> None:
    session = chat.Chat(info_file=out)
    assert session.session_id.startswith("chat-") and len(session.session_id) == 13
    first = session.session_id
    fake_gemini.lookup_then_reply()
    assert session.send("Where is ORD-1001?") == "Order ORD-1001 is delivered."
    assert len(session.history) == 2 and session.last_ids is not None

    assert session.command("/help") is True and "/orders" in out.text()
    out.lines.clear()
    assert session.command("/orders") is True
    for order_id in ("ORD-1001", "ORD-SLOW-9", "ORD-ERR-9", "ORD-HIGH-9", "ORD-FAKE-0000"):
        assert order_id in out.text()
    out.lines.clear()
    session.command("/session")
    assert first in out.text() and "support-agent" in out.text() and session.last_ids[0] in out.text()
    out.lines.clear()
    assert session.command("/bogus") is True
    assert "Unknown command" in out.text() and "/quit" in out.text()
    assert len(session.history) == 2  # unknown commands never reach the model
    out.lines.clear()
    session.command("/good")  # no feedback queue in this session
    assert "not available" in out.text()

    # A Gemini error prints a message, returns None, and leaves history alone.
    fake_gemini(fakes.client_error(400, "INVALID_ARGUMENT"))
    out.lines.clear()
    assert session.send("this fails") is None
    assert len(session.history) == 2 and "Gemini returned an error" in out.text()
    fake_gemini(support_agent.GeminiRetryError("budget"))
    out.lines.clear()
    assert session.send("this is rate limited") is None
    assert len(session.history) == 2 and "not answered" in out.text()

    assert session.command("/new") is True
    assert session.session_id != first and session.history == [] and session.last_ids is None
    assert session.command("/quit") is False


def test_chat_prints_tool_calls(fake_gemini, out, spans) -> None:
    session = chat.Chat(info_file=out)
    support_agent.TOOL_LISTENER = session.print_tool
    fake_gemini.lookup_then_reply()
    session.send("Where is ORD-1001?")
    assert "[tool] lookup_order(order_id='ORD-1001') -> ok" in out.text(), out.text()
    # Printing must not add or change spans.
    assert [s.name for s in spans.all()].count("lookup_order") == 1


def test_chat_bad_mentions_the_queue(fake_gemini, out) -> None:
    session = chat.Chat(info_file=out, feedback=feedback.FeedbackQueue(send=lambda *a, **k: (0, {})))
    fake_gemini.lookup_then_reply()
    session.send("Where is ORD-1001?")
    out.lines.clear()
    session.feedback.start = lambda: None  # no background thread in this test
    session.command("/bad too slow")
    assert "review queue" in out.text()
    out.lines.clear()
    session.command("/good")
    assert "review queue" not in out.text()


# --- chat.py -m --------------------------------------------------------------


def test_single_message_prints_only_the_reply_on_stdout(
    fake_gemini, run_main, provider, spans, capsys
) -> None:
    fake_gemini.lookup_then_reply()

    assert run_main(chat, "-m", "Where is ORD-1001?") == 0

    captured = capsys.readouterr()
    assert captured.out == "Order ORD-1001 is delivered.\n"
    assert "session=chat-" in captured.err and "trace=" in captured.err
    assert "[tool] lookup_order" in captured.err
    assert provider.shutdown_calls == 1
    assert len(spans.named("run_turn")) == 1


def test_single_message_gemini_error_returns_1(fake_gemini, run_main, provider, capsys) -> None:
    fake_gemini(fakes.client_error(400, "INVALID_ARGUMENT"))

    assert run_main(chat, "-m", "boom") == 1

    captured = capsys.readouterr()
    assert captured.out == ""
    assert "Gemini returned an error (400: INVALID_ARGUMENT)" in captured.err
    assert provider.shutdown_calls == 1


def test_single_message_daily_cap_exits_cleanly(
    fake_gemini, run_main, no_sleep, provider, capsys
) -> None:
    models = fake_gemini(fakes.quota_429(daily=True))

    assert run_main(chat, "-m", "hi") == 0

    captured = capsys.readouterr()
    assert captured.out == ""
    assert "daily cap" in captured.err
    assert models.count == 1 and no_sleep == []
    assert provider.shutdown_calls == 1


def test_single_message_missing_key_returns_1(run_main, monkeypatch, provider, capsys) -> None:
    monkeypatch.delenv("GEMINI_API_KEY")

    assert run_main(chat, "-m", "hi") == 1

    captured = capsys.readouterr()
    assert captured.out == ""
    assert "Missing GEMINI_API_KEY" in captured.err
    assert provider.shutdown_calls == 1
