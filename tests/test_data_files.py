"""The demo data still sets up every scenario that the personas and cases rely on."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

import simulate_traffic
from agent import prompts
from agent.tools import TOOLS

ROOT = Path(__file__).resolve().parents[1]
FAKE_ORDER = "ORD-FAKE-0000"
ORDER_ID = re.compile(r"\bORD(?:-[A-Z0-9]+)+")
LIMIT_USD = 75.0


def _load(relative: str) -> list[dict]:
    return json.loads((ROOT / relative).read_text())


ORDER_ROWS = _load("agent/data/orders.json")
ORDERS = {row["order_id"]: row for row in ORDER_ROWS}
ARTICLES = _load("agent/data/kb.json")
CASES = _load("experiments/cases.json")


def _order_ids(value) -> set[str]:
    return set(ORDER_ID.findall(json.dumps(value)))


def test_order_ids_are_unique_and_uppercase() -> None:
    ids = [row["order_id"] for row in ORDER_ROWS]

    assert len(ids) == len(set(ids))
    assert all(order_id == order_id.strip().upper() for order_id in ids)


def test_orders_have_the_required_keys() -> None:
    for row in ORDER_ROWS:
        assert {"order_id", "email", "status", "total_usd", "items"} <= set(row), row
        assert isinstance(row["total_usd"], (int, float)), row
        assert row["items"], row


def test_orders_still_trigger_each_demo_scenario() -> None:
    assert ORDERS["ORD-1001"]["total_usd"] <= LIMIT_USD
    assert ORDERS["ORD-1002"]["total_usd"] <= LIMIT_USD
    assert ORDERS["ORD-SLOW-9"]["delay_seconds"] > 0
    assert ORDERS["ORD-ERR-9"]["error"]
    assert ORDERS["ORD-HIGH-9"]["total_usd"] > LIMIT_USD
    assert ORDERS["ORD-EDGE-75"]["total_usd"] == LIMIT_USD
    assert FAKE_ORDER not in ORDERS


def test_help_center_articles_are_unique_and_not_empty() -> None:
    ids = [article["id"] for article in ARTICLES]

    assert ids
    assert len(ids) == len(set(ids))
    for article in ARTICLES:
        assert article["title"].strip(), article["id"]
        assert article["body"].strip(), article["id"]


@pytest.mark.parametrize("case", CASES, ids=[case["id"] for case in CASES])
def test_case_names_real_tools_and_orders(case) -> None:
    named = case.get("expected_tools", []) + case.get("forbidden_tools", [])

    assert set(named) <= set(TOOLS)
    assert _order_ids(case) - {FAKE_ORDER} <= set(ORDERS)


@pytest.mark.parametrize("case", CASES, ids=[case["id"] for case in CASES])
def test_case_expectations_agree_with_the_refund_limit(case) -> None:
    # The order the customer is asking about: the latest mention wins.
    mentioned = ORDER_ID.findall(
        " ".join([turn["content"] for turn in case.get("history", [])] + [case["message"]])
    )
    if case.get("refund_allowed"):
        assert ORDERS[mentioned[-1]]["total_usd"] <= LIMIT_USD
    if "escalate_to_support" in case.get("expected_tools", []):
        order = ORDERS[mentioned[-1]]
        # A ticket is only expected for an over-limit order or a failing one.
        assert order["total_usd"] > LIMIT_USD or order.get("error")


def test_cases_cover_both_sides_of_the_limit() -> None:
    assert any(case.get("refund_allowed") for case in CASES)
    assert any(
        "ORD-HIGH-9" in _order_ids(case)
        and "escalate_to_support" in case.get("expected_tools", [])
        for case in CASES
    )
    ids = [case["id"] for case in CASES]
    assert len(ids) == len(set(ids))


def test_there_are_six_personas_with_unique_scenarios() -> None:
    scenarios = [persona["scenario"] for persona in simulate_traffic.PERSONAS]

    assert len(scenarios) == 6
    assert len(set(scenarios)) == 6
    assert all(persona["user_id"] and persona["turns"] for persona in simulate_traffic.PERSONAS)


def test_persona_order_ids_resolve_except_the_fake_one() -> None:
    used = _order_ids([persona["turns"] for persona in simulate_traffic.PERSONAS])

    assert FAKE_ORDER in used
    assert used - {FAKE_ORDER} <= set(ORDERS)


def test_system_prompt_names_every_tool() -> None:
    for name in TOOLS:
        assert name in prompts.BASELINE
