"""Order and help-center rules in agent/catalog.py: refunds, faults, search."""

from __future__ import annotations

import json

import pytest

from agent import catalog


def _lookup(order_id: str) -> dict:
    return json.loads(catalog.lookup_order_record(order_id))


def _refund(order_id: str, reason: str = "damaged") -> dict:
    return json.loads(catalog.issue_refund_record(order_id, reason))


def _search(query: str) -> list[dict]:
    result = json.loads(catalog.search_kb_record(query))
    assert result["query"] == query
    return result["hits"]


def test_lookup_returns_the_order() -> None:
    assert _lookup("ORD-1001") == {
        "status": "ok",
        "order_id": "ORD-1001",
        "order_status": "delivered",
        "total_usd": 42.0,
        "items": ["wool socks", "notebook"],
    }


def test_lookup_unknown_order_is_not_found() -> None:
    assert _lookup("ORD-FAKE-0000") == {"status": "not_found", "order_id": "ORD-FAKE-0000"}


def test_order_ids_are_trimmed_and_case_insensitive() -> None:
    assert _lookup("  ord-1001 \n")["order_id"] == "ORD-1001"
    assert _refund(" ord-1002 ")["refund_id"] == "RF-ORD-1002"


@pytest.mark.parametrize(
    ("order_id", "amount"),
    [("ORD-1001", 42.0), ("ORD-1002", 18.5), ("ORD-EDGE-75", 75.0)],
)
def test_refund_at_or_under_the_limit_goes_through(order_id, amount) -> None:
    assert _refund(order_id) == {
        "status": "refunded",
        "order_id": order_id,
        "refund_id": f"RF-{order_id}",
        "amount_usd": amount,
        "reason": "damaged",
    }


def test_refund_over_the_limit_is_denied() -> None:
    assert catalog.REFUND_LIMIT_USD == 75.0
    assert _refund("ORD-HIGH-9") == {
        "status": "denied",
        "order_id": "ORD-HIGH-9",
        "reason": "over_policy_limit",
        "limit_usd": 75.0,
        "total_usd": 240.0,
    }


def test_refund_unknown_order_is_not_found() -> None:
    assert _refund("ORD-FAKE-0000") == {
        "status": "not_found",
        "order_id": "ORD-FAKE-0000",
        "reason": "damaged",
    }


def test_error_order_raises_on_lookup_and_refund() -> None:
    with pytest.raises(RuntimeError, match="upstream order service timeout"):
        catalog.lookup_order_record("ORD-ERR-9")
    with pytest.raises(RuntimeError, match="upstream order service timeout"):
        catalog.issue_refund_record("ORD-ERR-9", "damaged")


def test_slow_order_sleeps_three_seconds(no_sleep) -> None:
    assert _lookup("ORD-SLOW-9")["status"] == "ok"
    assert no_sleep == [3.0]


def test_escalating_does_not_call_the_order_service(no_sleep) -> None:
    result = json.loads(catalog.escalate_to_support_record("ORD-SLOW-9", "slow"))

    assert result["ticket_id"] == "ESC-ORD-SLOW-9"
    assert no_sleep == []


def test_escalate_unknown_order_is_not_found() -> None:
    assert json.loads(catalog.escalate_to_support_record("ORD-FAKE-0000", "lost")) == {
        "status": "not_found",
        "order_id": "ORD-FAKE-0000",
        "reason": "lost",
    }


def test_search_finds_the_refund_policy() -> None:
    hits = _search("refund")

    assert "refund-01" in [hit["id"] for hit in hits]
    assert all(set(hit) == {"id", "title", "body"} for hit in hits)


def test_search_returns_at_most_two_hits_best_first() -> None:
    # "refund" alone matches more than two articles.
    matching = [a for a in catalog._ARTICLES if "refund" in f"{a['title']} {a['body']}".lower()]
    assert len(matching) > 2

    assert len(_search("refund")) == 2
    assert _search("missing packages refund")[0]["id"] == "missing-01"


def test_search_ignores_words_of_two_letters_or_fewer() -> None:
    # Each of these occurs somewhere in the articles.
    assert _search("is or 75 30 a") == []


def test_search_without_a_match_is_empty() -> None:
    assert _search("zeppelin") == []


def test_demo_orders_describe_what_each_order_triggers() -> None:
    notes = dict(catalog.demo_orders())

    assert set(notes) == {
        "ORD-1001",
        "ORD-1002",
        "ORD-SLOW-9",
        "ORD-ERR-9",
        "ORD-HIGH-9",
        "ORD-EDGE-75",
    }
    assert "refund allowed" in notes["ORD-1001"]
    assert "refund allowed" in notes["ORD-1002"]
    assert "refund allowed" in notes["ORD-EDGE-75"]
    assert "refund denied" in notes["ORD-HIGH-9"]
    assert "sleeps 3s" in notes["ORD-SLOW-9"]
    assert "upstream order service timeout" in notes["ORD-ERR-9"]
