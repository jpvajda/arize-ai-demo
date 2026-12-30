"""The one REST v2 helper every script and the agent share.

`request` never raises and never prints the key. Status 0 means there was no
usable response (missing key, network error, timeout, or a success body that is
not JSON).
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.parse
import urllib.request

API = "https://api.arize.com"


def request(
    method: str, path: str, body: dict | None = None, timeout: float = 30.0
) -> tuple[int, dict]:
    """(status, json) for one call to the Arize REST API."""
    key = os.environ.get("ARIZE_API_KEY", "").strip()
    if not key:
        return 0, {"detail": "ARIZE_API_KEY is not set"}
    http = urllib.request.Request(
        API + path,
        data=None if body is None else json.dumps(body).encode(),
        method=method,
        headers={
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        },
    )
    try:
        with urllib.request.urlopen(http, timeout=timeout) as response:
            raw = response.read().decode(errors="replace")
            try:
                return response.status, json.loads(raw) if raw else {}
            except json.JSONDecodeError:
                # Status 0, so no caller mistakes this for an empty success.
                return 0, {"detail": f"invalid JSON in HTTP {response.status} response"}
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode(errors="replace")
        try:
            return exc.code, json.loads(detail)
        except json.JSONDecodeError:
            return exc.code, {"detail": detail[:300]}
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        return 0, {"detail": f"network error: {type(exc).__name__}"}


def space_id() -> str:
    return os.environ.get("ARIZE_SPACE_ID", "").strip()


def find_named(
    path: str, key: str, name: str, send=request, params: dict | None = None
) -> dict | None:
    """First item whose `name` equals `name` exactly, or None. Walks every page.

    List endpoints take `name` as a case-insensitive substring filter, so the
    exact match happens here. Raises RuntimeError when a list call fails.
    """
    query = {"name": name, "limit": "100", **(params or {})}
    if space_id() and "space_id" not in query:
        query["space_id"] = space_id()
    while True:
        status, payload = send("GET", f"{path}?{urllib.parse.urlencode(query)}")
        if status != 200:
            raise RuntimeError(f"GET {path} failed (HTTP {status}): {_detail(payload)}")
        for item in payload.get(key, []):
            if item.get("name") == name:
                return item
        cursor = (payload.get("pagination") or {}).get("next_cursor")
        if not cursor:
            return None
        query["cursor"] = cursor


def _detail(payload: dict) -> str:
    return str(payload.get("detail") or payload.get("message") or payload)[:300]
