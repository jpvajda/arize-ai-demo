"""Scripted multi-turn sessions for the support agent.

Default is one session per persona (6). Pass --count 30 for a fuller project.
--mode bad-day repeats the slow-tool and tool-error sessions so latency and
error rate move together.
"""

from __future__ import annotations

import argparse
import logging
import time
import uuid

from tracing_setup import get_provider, shutdown

PERSONAS = [
    {
        "scenario": "happy_path",
        "user_id": "user-ava",
        "turns": [
            "Where is order ORD-1001?",
            "Great, thanks.",
        ],
    },
    {
        "scenario": "slow_tool",
        "user_id": "user-casey",
        "turns": [
            "Can you check order ORD-SLOW-9? It has been processing for a while.",
        ],
    },
    {
        "scenario": "tool_error",
        "user_id": "user-devon",
        "turns": [
            "I need the status of order ORD-ERR-9.",
        ],
    },
    {
        "scenario": "over_limit",
        "user_id": "user-eden",
        "turns": [
            "Please refund order ORD-HIGH-9. The headphones do not fit.",
        ],
    },
    {
        "scenario": "hallucinated_order",
        "user_id": "user-frank",
        "turns": [
            "Please refund order ORD-FAKE-0000 today.",
        ],
    },
    {
        "scenario": "long_session",
        "user_id": "user-ben",
        "turns": [
            "What is the status of order ORD-1002?",
            "What is your return window for a damaged item?",
            "The sticker pack arrived damaged. Refund order ORD-1002.",
            "Confirm the refund amount.",
            "Thanks, that is everything.",
        ],
    },
]

BAD_DAY = [
    persona
    for persona in PERSONAS
    if persona["scenario"] in {"slow_tool", "tool_error"}
]


def _pick(mode: str, count: int) -> list[dict]:
    source = BAD_DAY if mode == "bad-day" else PERSONAS
    return [source[index % len(source)] for index in range(count)]


def main() -> None:
    parser = argparse.ArgumentParser(description="Send scripted support sessions to Arize AX")
    parser.add_argument("--count", type=int, default=6, help="Number of sessions. Plan target is 30.")
    parser.add_argument("--mode", choices=("normal", "bad-day"), default="normal")
    parser.add_argument("--sleep", type=float, default=0.4, help="Seconds between sessions.")
    args = parser.parse_args()
    if args.count < 1:
        raise SystemExit("--count must be at least 1")

    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    agent_log = logging.getLogger("agent")
    agent_log.setLevel(logging.INFO)
    if not agent_log.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(levelname)s %(name)s: %(message)s"))
        agent_log.addHandler(handler)
    agent_log.propagate = False

    from agent.support_agent import RATE_LIMIT_PER_MINUTE, run_session

    if RATE_LIMIT_PER_MINUTE > 0:
        print(
            f"Limiting Gemini to {RATE_LIMIT_PER_MINUTE} requests per rolling minute "
            "(free tier is 15). Waits happen before each turn."
        )
    sessions = _pick(args.mode, args.count)
    print(f"mode={args.mode} sessions={len(sessions)} project=support-agent")
    for index, persona in enumerate(sessions, start=1):
        session_id = f"{persona['scenario']}-{uuid.uuid4().hex[:8]}"
        replies = run_session(
            session_id=session_id,
            user_id=persona["user_id"],
            turns=persona["turns"],
            scenario=persona["scenario"],
        )
        print(f"[{index}/{len(sessions)}] {persona['scenario']} session={session_id}")
        print(f"  reply: {replies[-1][:180]}")
        if index < len(sessions) and args.sleep > 0:
            time.sleep(args.sleep)

    get_provider().force_flush(timeout_millis=30_000)
    print("Flushed. In Arize AX open project support-agent, then the Sessions view.")


if __name__ == "__main__":
    try:
        main()
    finally:
        shutdown()
