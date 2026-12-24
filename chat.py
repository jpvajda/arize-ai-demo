"""Chat with the support agent from the terminal. Every turn is traced to Arize.

    doppler run -- uv run python chat.py
    doppler run -- uv run python chat.py -m "Where is order ORD-1001?"

Type /help for commands. /good and /bad rate the last turn in Arize.
"""

from __future__ import annotations

import argparse
import logging
import sys
import uuid

try:
    import readline  # noqa: F401  arrow keys and history in input()
except ImportError:
    pass

from config import PROJECT_NAME
from tracing_setup import get_provider, shutdown

HELP = """Commands:
  /help           this list
  /new            new session id, empty history
  /orders         demo order ids and what each one triggers
  /session        session id, last trace id, project name
  /good [note]    thumbs up on the last turn, optional note
  /bad [note]     thumbs down on the last turn, optional note; also adds it to
                  the "Support Agent Queue" annotation queue
  /quit           exit (Ctrl-D and Ctrl-C also work)"""

# How long to wait at exit for feedback to land (spans take 30s to a few minutes).
FEEDBACK_EXIT_WAIT_SECONDS = 150.0


class Chat:
    def __init__(self, user_id: str = "user-local", info_file=None, feedback=None):
        self.user_id = user_id
        self.info_file = info_file or sys.stdout
        self.feedback = feedback
        self.new_session()
        self.last_ids: tuple[str, str] | None = None  # (trace_id, span_id)

    def say(self, text: str = "") -> None:
        print(text, file=self.info_file, flush=True)

    def new_session(self) -> None:
        self.session_id = f"chat-{uuid.uuid4().hex[:8]}"
        self.history: list[dict] = []
        self.last_ids = None

    # --- turns -------------------------------------------------------------

    def send(self, text: str) -> str | None:
        """Run one turn. None means it failed and history is unchanged."""
        from google.genai import errors as genai_errors

        from agent import support_agent

        try:
            return support_agent.run_one_turn(
                self.session_id, self.user_id, "chat", text, self.history
            )
        except support_agent.GeminiRetryError as exc:
            self.say(f"Gemini is busy or rate limited, so this turn was not answered. ({exc})")
        except genai_errors.APIError as exc:
            self.say(
                f"Gemini returned an error ({getattr(exc, 'code', '?')}: "
                f"{getattr(exc, 'status', None) or type(exc).__name__}). Try again."
            )
        except support_agent.NETWORK_ERRORS as exc:
            self.say(f"Could not reach Gemini ({type(exc).__name__}). Check the network and try again.")
        finally:
            self.last_ids = support_agent.last_turn()
        self.say("That message was not added to the conversation.")
        return None

    def print_tool(self, name: str, args: dict, ok: bool, status: str | None) -> None:
        shown = ", ".join(f"{key}={value!r}" for key, value in args.items())
        result = "ok" if ok else "error"
        if ok and status and status != "ok":
            result = f"ok ({status})"
        self.say(f"  [tool] {name}({shown}) -> {result}")

    # --- commands ----------------------------------------------------------

    def command(self, line: str) -> bool:
        """Handle a slash command. Returns False to quit."""
        name, _, rest = line.strip().partition(" ")
        name = name.lower()
        if name in ("/quit", "/exit", "/q"):
            return False
        if name == "/help":
            self.say(HELP)
        elif name == "/new":
            self.new_session()
            self.say(f"New session {self.session_id}.")
        elif name == "/orders":
            from agent.catalog import demo_orders

            for order_id, note in demo_orders():
                self.say(f"  {order_id:<12} {note}")
            self.say(f"  {'ORD-FAKE-0000':<12} not in the catalog, so tools return not_found")
        elif name == "/session":
            trace_id = self.last_ids[0] if self.last_ids else "(no turn yet)"
            self.say(f"session: {self.session_id}")
            self.say(f"trace:   {trace_id}")
            self.say(f"project: {PROJECT_NAME}")
            for item in (self.feedback.items if self.feedback else []):
                self.say(f"feedback: {item.describe()}")
        elif name in ("/good", "/bad"):
            self.rate(name[1:], rest.strip())
        else:
            self.say(f"Unknown command {name}.")
            self.say(HELP)
        return True

    def rate(self, verdict: str, note: str) -> None:
        if self.last_ids is None:
            self.say("Nothing to rate yet. Send a message first.")
            return
        if self.feedback is None:
            self.say("Feedback is not available in this mode.")
            return
        # The span has to be exported before Arize can find it.
        get_provider().force_flush(timeout_millis=10_000)
        self.feedback.add(self.last_ids[1], verdict, note)
        self.feedback.start()
        extra = " and the review queue" if verdict == "bad" else ""
        self.say(
            f"Queued /{verdict}{extra} for span {self.last_ids[1]}. It lands once Arize can see "
            "the span (30s to a few minutes). Check with /session."
        )

    def finish_feedback(self) -> None:
        if self.feedback is None or not self.feedback.items:
            return
        if self.feedback.pending():
            self.say(
                f"Waiting up to {FEEDBACK_EXIT_WAIT_SECONDS:.0f}s for feedback to land (Ctrl-C to skip)..."
            )
            try:
                self.feedback.wait(FEEDBACK_EXIT_WAIT_SECONDS)
            except KeyboardInterrupt:
                pass
        for item in self.feedback.items:
            self.say(f"feedback: {item.describe()}")
        if self.feedback.pending():
            self.say("Feedback did NOT land. Re-run later or add it in the Arize UI.")


def _setup_logging() -> None:
    log = logging.getLogger("agent")
    log.setLevel(logging.INFO)
    if not log.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(levelname)s %(name)s: %(message)s"))
        log.addHandler(handler)
    log.propagate = False


def repl(chat: Chat) -> int:
    chat.say(f"Northwind support chat. Session {chat.session_id}. /help for commands.")
    while True:
        try:
            line = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            chat.say("")
            return 0
        if not line:
            continue
        if line.startswith("/"):
            if not chat.command(line):
                return 0
            continue
        reply = chat.send(line)
        if reply is not None:
            chat.say(f"agent> {reply}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Chat with the mock support agent")
    parser.add_argument("--user", default="user-local", help="user.id on every turn")
    parser.add_argument("-m", "--message", help="send one message, print the reply, and exit")
    args = parser.parse_args()

    _setup_logging()
    from agent import support_agent
    from observe.feedback import FeedbackQueue

    single = args.message is not None
    # In single-message mode stdout carries only the reply.
    chat = Chat(args.user, sys.stderr if single else sys.stdout, None if single else FeedbackQueue())
    support_agent.TOOL_LISTENER = chat.print_tool
    code = 0
    try:
        if single:
            reply = chat.send(args.message)
            if reply is None:
                code = 1
            else:
                print(reply)
                if chat.last_ids:
                    chat.say(f"session={chat.session_id} trace={chat.last_ids[0]} span={chat.last_ids[1]}")
        else:
            code = repl(chat)
        chat.finish_feedback()
    except SystemExit as stop:
        # Daily cap or a missing key. The message says which.
        message = str(stop.code) if isinstance(stop.code, str) else ""
        if message:
            chat.say(message)
        code = 0 if "daily cap" in message else 1
    except KeyboardInterrupt:
        chat.say("")
    finally:
        shutdown()
    return code


if __name__ == "__main__":
    sys.exit(main())
