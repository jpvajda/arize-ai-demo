"""Thumbs up/down feedback on a turn's root AGENT span.

Uses REST API v2 `POST /v2/spans/annotate` (beta). Annotation names must match
existing annotation configs: "thumbs up/down" (labels "thumbs up" score 1,
"thumbs down" score 0, set by the label) and the FREEFORM config "notes".

Spans take from about 30 seconds to a few minutes to become queryable. The API
answers 404 until then, so `FeedbackQueue` keeps retrying in a background thread
until a deadline. The key comes from ARIZE_API_KEY and is never printed.

A `/bad` turn is also added to the annotation queue "Support Agent Queue"
(`POST /v2/annotation-queues/{id}/records`) so a person can review it. The
annotation and the queue record are two separate writes with separate state,
so one failing never hides or repeats the other. A missing queue is reported,
not treated as a failure.
"""

from __future__ import annotations

import os
import threading
import time
import urllib.parse
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from config import PROJECT_NAME
from observe.arize_rest import find_named, request

RATING_CONFIG = "thumbs up/down"
NOTES_CONFIG = "notes"
QUEUE_NAME = "Support Agent Queue"
# Send the label only. The API rejects a score on a categorical config (HTTP 422)
# and derives it from the label: "thumbs up" is 1, "thumbs down" is 0.
RATINGS = {
    "good": {"label": "thumbs up"},
    "bad": {"label": "thumbs down"},
}


def build_payload(project_id: str, span_id: str, verdict: str, note: str = "") -> dict:
    values = [{"name": RATING_CONFIG, **RATINGS[verdict]}]
    if note.strip():
        values.append({"name": NOTES_CONFIG, "text": note.strip()})
    return {
        "project_id": project_id,
        "granularity": "SPAN",
        "annotations": [{"record_id": span_id, "values": values}],
    }


def resolve_project_id(send=request) -> tuple[str | None, str]:
    """Project id for PROJECT_NAME. Returns (id, "") or (None, reason)."""
    query = {"name": PROJECT_NAME, "limit": "50"}
    space = os.environ.get("ARIZE_SPACE_ID", "").strip()
    if space:
        query["space_id"] = space
    status, payload = send("GET", "/v2/projects?" + urllib.parse.urlencode(query))
    if status != 200:
        return None, f"project lookup failed (HTTP {status})"
    for project in payload.get("projects", []):
        if project.get("name") == PROJECT_NAME:
            return project["id"], ""
    return None, f"project {PROJECT_NAME} not found yet"


def build_queue_payload(project_id: str, span_id: str, start: datetime, end: datetime) -> dict:
    """Body for POST /v2/annotation-queues/{id}/records. The window is at most 7 days."""
    return {
        "record_sources": [
            {
                "record_type": "SPAN",
                "project_id": project_id,
                "start_time": start.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "end_time": end.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "span_ids": [span_id],
            }
        ]
    }


RETRYABLE = (0, 404, 429, 500, 502, 503, 504)


@dataclass
class Item:
    span_id: str
    verdict: str
    note: str
    deadline: float
    created: datetime
    state: str = "pending"  # annotation: pending, sent, failed, expired
    detail: str = ""
    # Review queue, /bad only: skipped (not wanted or no queue), pending, sent, failed, expired
    queue_state: str = "skipped"
    queue_detail: str = ""

    def waiting(self) -> bool:
        return "pending" in (self.state, self.queue_state)

    def describe(self) -> str:
        what = f"/{self.verdict}" + (" + note" if self.note else "")
        text = f"{what} on span {self.span_id}: annotation {self.state}"
        if self.detail:
            text += f" ({self.detail})"
        if self.verdict == "bad":
            text += f"; queue {self.queue_state}"
            if self.queue_detail:
                text += f" ({self.queue_detail})"
        return text


class FeedbackQueue:
    """Queue feedback and retry until the span is queryable or the deadline passes."""

    def __init__(
        self,
        send=request,
        clock=time.monotonic,
        max_wait=300.0,
        interval=10.0,
        wall=lambda: datetime.now(timezone.utc),
    ):
        self._send = send
        self._clock = clock
        self._wall = wall
        self.max_wait = max_wait
        self.interval = interval
        self.items: list[Item] = []
        self._project_id: str | None = None
        self._queue_id: str | None = None
        self._queue_missing = False
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def add(self, span_id: str, verdict: str, note: str = "") -> Item:
        item = Item(span_id, verdict, note, self._clock() + self.max_wait, self._wall())
        if verdict == "bad":
            item.queue_state = "pending"
        with self._lock:
            self.items.append(item)
        return item

    def pending(self) -> list[Item]:
        with self._lock:
            return [item for item in self.items if item.waiting()]

    def step(self) -> None:
        """One pass over the pending items. Each write is tried only while it is pending."""
        for item in self.pending():
            if item.state == "pending":
                self._annotate(item)
            if item.queue_state == "pending":
                self._enqueue(item)

    def _project(self, item: Item, *, queue: bool) -> str | None:
        if self._project_id is None:
            self._project_id, reason = resolve_project_id(self._send)
            if self._project_id is None:
                if queue:
                    item.queue_detail = reason
                    self._maybe_expire_queue(item)
                else:
                    item.detail = reason
                    self._maybe_expire(item)
        return self._project_id

    def _annotate(self, item: Item) -> None:
        project_id = self._project(item, queue=False)
        if project_id is None:
            return
        status, payload = self._send(
            "POST",
            "/v2/spans/annotate",
            build_payload(project_id, item.span_id, item.verdict, item.note),
        )
        if status in (200, 201, 202):
            item.state, item.detail = "sent", ""
        elif status in RETRYABLE:
            item.detail = (
                "HTTP 404, span not queryable yet" if status == 404 else f"HTTP {status}"
            )
            self._maybe_expire(item)
        else:
            item.state = "failed"
            message = payload.get("detail") or payload.get("message") or payload
            item.detail = f"HTTP {status}: {str(message)[:200]}"

    def _lookup_queue(self, item: Item) -> bool:
        """True when the queue id is known. Sets the item's queue state otherwise."""
        if self._queue_id is not None:
            return True
        if self._queue_missing:
            item.queue_state = "skipped"
            item.queue_detail = self._missing_text()
            return False
        try:
            found = find_named("/v2/annotation-queues", "annotation_queues", QUEUE_NAME, self._send)
        except RuntimeError as exc:
            item.queue_detail = str(exc)[:160]
            self._maybe_expire_queue(item)
            return False
        if found is None:
            self._queue_missing = True
            item.queue_state = "skipped"
            item.queue_detail = self._missing_text()
            return False
        self._queue_id = found["id"]
        return True

    @staticmethod
    def _missing_text() -> str:
        return f'no annotation queue named "{QUEUE_NAME}" in this space; create it in Arize to use it'

    def _enqueue(self, item: Item) -> None:
        if not self._lookup_queue(item):
            return
        project_id = self._project(item, queue=True)
        if project_id is None:
            return
        status, payload = self._send(
            "POST",
            f"/v2/annotation-queues/{urllib.parse.quote(self._queue_id, safe='')}/records",
            build_queue_payload(
                project_id,
                item.span_id,
                item.created - timedelta(hours=1),
                self._wall() + timedelta(minutes=1),
            ),
        )
        if status in (200, 201):  # 200 means the span was already in the queue
            item.queue_state, item.queue_detail = "sent", ""
        elif status in RETRYABLE:
            item.queue_detail = "HTTP 404, span not queryable yet" if status == 404 else f"HTTP {status}"
            self._maybe_expire_queue(item)
        else:
            item.queue_state = "failed"
            message = payload.get("detail") or payload.get("message") or payload
            item.queue_detail = f"HTTP {status}: {str(message)[:200]}"

    def _maybe_expire(self, item: Item) -> None:
        if self._clock() >= item.deadline:
            item.state = "expired"
            item.detail = f"gave up after {self.max_wait:.0f}s; last: {item.detail}"

    def _maybe_expire_queue(self, item: Item) -> None:
        if self._clock() >= item.deadline:
            item.queue_state = "expired"
            item.queue_detail = f"gave up after {self.max_wait:.0f}s; last: {item.queue_detail}"

    def start(self) -> None:
        """Retry in the background. Safe to call after every add()."""
        if self._thread is None or not self._thread.is_alive():
            self._stop.clear()
            self._thread = threading.Thread(target=self._run, daemon=True)
            self._thread.start()
        self._wake.set()

    def _run(self) -> None:
        while not self._stop.is_set():
            self._wake.clear()
            self.step()
            if not self.pending():
                return
            self._wake.wait(self.interval)

    def wait(self, timeout: float) -> list[Item]:
        """Block up to `timeout` seconds. Returns the items still pending."""
        end = time.monotonic() + timeout
        while self.pending() and time.monotonic() < end:
            if self._thread is None or not self._thread.is_alive():
                self.start()
            time.sleep(0.5)
        self._stop.set()
        self._wake.set()
        return self.pending()
