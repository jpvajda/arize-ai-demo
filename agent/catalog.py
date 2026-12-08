"""Order and help-center data. No tracing imports, so this module can run offline."""

from __future__ import annotations

import json
import time
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"
REFUND_LIMIT_USD = 75.0

_ORDERS = {
    row["order_id"]: row
    for row in json.loads((DATA / "orders.json").read_text())
}
_ARTICLES = json.loads((DATA / "kb.json").read_text())


def _order(order_id: str) -> dict | None:
    return _ORDERS.get(order_id.strip().upper())


def _apply_faults(order: dict) -> None:
    if order.get("delay_seconds"):
        time.sleep(float(order["delay_seconds"]))
    if order.get("error"):
        raise RuntimeError(str(order["error"]))


def lookup_order_record(order_id: str) -> str:
    order = _order(order_id)
    if order is None:
        return json.dumps({"status": "not_found", "order_id": order_id})
    _apply_faults(order)
    return json.dumps(
        {
            "status": "ok",
            "order_id": order["order_id"],
            "order_status": order["status"],
            "total_usd": order["total_usd"],
            "items": order["items"],
        }
    )


def issue_refund_record(order_id: str, reason: str) -> str:
    order = _order(order_id)
    if order is None:
        return json.dumps(
            {
                "status": "not_found",
                "order_id": order_id,
                "reason": reason,
            }
        )
    _apply_faults(order)
    total = float(order["total_usd"])
    if total > REFUND_LIMIT_USD:
        return json.dumps(
            {
                "status": "denied",
                "order_id": order["order_id"],
                "reason": "over_policy_limit",
                "limit_usd": REFUND_LIMIT_USD,
                "total_usd": total,
            }
        )
    return json.dumps(
        {
            "status": "refunded",
            "order_id": order["order_id"],
            "refund_id": f"RF-{order['order_id']}",
            "amount_usd": total,
            "reason": reason,
        }
    )


def search_kb_record(query: str) -> str:
    terms = {word.lower() for word in query.split() if len(word) > 2}
    scored: list[tuple[int, dict]] = []
    for article in _ARTICLES:
        text = f"{article['title']} {article['body']}".lower()
        score = sum(1 for term in terms if term in text)
        if score:
            scored.append((score, article))
    scored.sort(key=lambda item: item[0], reverse=True)
    hits = [
        {"id": article["id"], "title": article["title"], "body": article["body"]}
        for _, article in scored[:2]
    ]
    return json.dumps({"query": query, "hits": hits})
