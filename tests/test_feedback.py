"""Thumbs up/down feedback: payloads, retries, and the review queue."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from observe import feedback


def test_feedback_payload_and_queue() -> None:
    payload = feedback.build_payload("proj-1", "abc123", "good", " solid answer ")
    assert payload == {
        "project_id": "proj-1",
        "granularity": "SPAN",
        "annotations": [
            {
                "record_id": "abc123",
                "values": [
                    {"name": "thumbs up/down", "label": "thumbs up"},
                    {"name": "notes", "text": "solid answer"},
                ],
            }
        ],
    }
    bad = feedback.build_payload("proj-1", "abc123", "bad")
    assert bad["annotations"][0]["values"] == [
        {"name": "thumbs up/down", "label": "thumbs down"}
    ]

    sent = []
    responses = [(404, {"detail": "span not found"}), (202, {})]

    def fake_send(method, path, body=None):
        if method == "GET":
            assert path.startswith("/v2/projects?") and "name=support-agent" in path
            return 200, {"projects": [{"id": "proj-1", "name": "support-agent"}]}
        sent.append(body)
        return responses.pop(0)

    now = {"t": 0.0}
    queue = feedback.FeedbackQueue(send=fake_send, clock=lambda: now["t"], max_wait=100)
    item = queue.add("abc123", "good", "nice")
    queue.step()
    assert item.state == "pending" and "not queryable" in item.detail
    queue.step()
    assert item.state == "sent" and len(sent) == 2 and sent[1]["project_id"] == "proj-1"

    # A hard error fails immediately and the message carries no key.
    failing = feedback.FeedbackQueue(send=lambda m, p, b=None: (200, {"projects": [{"id": "p", "name": "support-agent"}]}) if m == "GET" else (400, {"detail": "no config named notes"}))
    broken = failing.add("x", "bad", "n")
    failing.step()
    assert broken.state == "failed" and "400" in broken.detail

    # A span that never shows up expires instead of retrying forever.
    stuck = feedback.FeedbackQueue(send=lambda m, p, b=None: (200, {"projects": [{"id": "p", "name": "support-agent"}]}) if m == "GET" else (404, {}), clock=lambda: now["t"], max_wait=50)
    missing = stuck.add("y", "good")
    now["t"] = 60.0
    stuck.step()
    assert missing.state == "expired"


def _queue_send(log, annotate=(202, {}), records=(201, {}), queues=None):
    """Fake Arize. `records` may be a list of responses used in order."""
    queues = [{"id": "q1", "name": "Support Agent Queue"}] if queues is None else queues
    records = list(records) if isinstance(records, list) else None

    def send(method, path, body=None):
        log.append((method, path, body))
        if path.startswith("/v2/projects?"):
            return 200, {"projects": [{"id": "proj-1", "name": "support-agent"}]}
        if path.startswith("/v2/annotation-queues?"):
            return 200, {"annotation_queues": queues}
        if path == "/v2/spans/annotate":
            return annotate
        if path == "/v2/annotation-queues/q1/records":
            return records.pop(0) if records is not None else (201, {})
        raise AssertionError(path)

    return send


def test_bad_feedback_also_goes_to_the_review_queue() -> None:
    now = datetime(2026, 12, 24, 12, 0, tzinfo=timezone.utc)
    log = []
    queue = feedback.FeedbackQueue(send=_queue_send(log), wall=lambda: now)
    good = queue.add("g1", "good")
    bad = queue.add("b1", "bad", "wrong")
    assert good.queue_state == "skipped" and bad.queue_state == "pending"
    queue.step()
    assert (good.state, bad.state, bad.queue_state) == ("sent", "sent", "sent")
    record_calls = [c for c in log if c[1].endswith("/records")]
    assert len(record_calls) == 1  # /good never touches the queue
    source = record_calls[0][2]["record_sources"][0]
    assert source["record_type"] == "SPAN" and source["span_ids"] == ["b1"] and source["project_id"] == "proj-1"
    start = datetime.fromisoformat(source["start_time"].replace("Z", "+00:00"))
    end = datetime.fromisoformat(source["end_time"].replace("Z", "+00:00"))
    assert timedelta(0) < end - start <= timedelta(days=7)
    assert "annotation sent" in bad.describe() and "queue sent" in bad.describe()
    queue.step()  # nothing pending, so nothing is written twice
    assert len([c for c in log if c[1] in ("/v2/spans/annotate",)]) == 2 and len(record_calls) == 1

    # A missing queue is reported, not a failure, and the annotation still lands.
    log.clear()
    missing = feedback.FeedbackQueue(send=_queue_send(log, queues=[]), wall=lambda: now)
    item = missing.add("b2", "bad")
    missing.step()
    assert item.state == "sent" and item.queue_state == "skipped"
    assert 'no annotation queue named "Support Agent Queue"' in item.describe()
    assert not missing.pending()

    # The annotation failing does not block the queue, and the queue is not written twice.
    log.clear()
    both = feedback.FeedbackQueue(send=_queue_send(log, annotate=(400, {"detail": "no config"})), wall=lambda: now)
    item = both.add("b3", "bad")
    both.step()
    assert item.state == "failed" and item.queue_state == "sent"
    both.step()
    assert len([c for c in log if c[1].endswith("/records")]) == 1

    # The queue not seeing the span yet retries only the queue. The annotation is not resent.
    log.clear()
    clock = {"t": 0.0}
    slow = feedback.FeedbackQueue(
        send=_queue_send(log, records=[(404, {}), (200, {"record_sources": []})]),
        clock=lambda: clock["t"], max_wait=100, wall=lambda: now,
    )
    item = slow.add("b4", "bad")
    slow.step()
    assert item.state == "sent" and item.queue_state == "pending" and "not queryable" in item.queue_detail
    slow.step()
    assert item.queue_state == "sent"  # 200 means it was already in the queue
    assert len([c for c in log if c[1] == "/v2/spans/annotate"]) == 1

    # A queue that never accepts the span expires on its own.
    stuck = feedback.FeedbackQueue(
        send=_queue_send([], records=[(404, {})] * 5), clock=lambda: clock["t"], max_wait=50, wall=lambda: now
    )
    item = stuck.add("b5", "bad")
    clock["t"] = 60.0
    stuck.step()
    assert item.state == "sent" and item.queue_state == "expired"


def test_resolve_project_id_reports_a_missing_project(arize_http):
    arize_http.add("GET", "/v2/projects", 200, {"projects": [{"id": "p9", "name": "support-agent-old"}]})
    assert feedback.resolve_project_id() == (None, "project support-agent not found yet")
    path = arize_http.calls[0].path
    assert "name=support-agent" in path and "space_id=test-space" in path


def test_resolve_project_id_reports_an_http_failure(arize_http):
    arize_http.add("GET", "/v2/projects", 500, {"detail": "boom"})
    assert feedback.resolve_project_id() == (None, "project lookup failed (HTTP 500)")
