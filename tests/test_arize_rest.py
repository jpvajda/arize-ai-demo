"""observe/arize_rest.py: the one REST v2 helper."""

from __future__ import annotations

import json
import urllib.error
import urllib.parse

import pytest

from observe import arize_rest

KEY = "test-arize-key"


@pytest.mark.parametrize("key", ["", "   ", None])
def test_no_key_makes_no_call(arize_http, monkeypatch, key):
    if key is None:
        monkeypatch.delenv("ARIZE_API_KEY")
    else:
        monkeypatch.setenv("ARIZE_API_KEY", key)
    assert arize_rest.request("GET", "/v2/projects") == (0, {"detail": "ARIZE_API_KEY is not set"})
    assert arize_http.calls == []


def test_success_sends_auth_and_json_and_parses_the_reply(arize_http):
    arize_http.add("POST", "/v2/things", 201, {"id": "t1"})
    assert arize_rest.request("POST", "/v2/things", {"name": "x"}) == (201, {"id": "t1"})
    call = arize_http.calls[0]
    assert (call.method, call.path, call.body) == ("POST", "/v2/things", {"name": "x"})
    assert call.headers["Authorization"] == f"Bearer {KEY}"
    assert call.headers["Content-Type"] == "application/json"


def test_empty_reply_and_no_body(arize_http):
    arize_http.add("GET", "/v2/things", 200, "")
    assert arize_rest.request("GET", "/v2/things") == (200, {})
    assert arize_http.calls[0].body is None


def test_http_error_with_json_body(arize_http):
    arize_http.add("GET", "/v2/things", 404, {"detail": "not found"})
    assert arize_rest.request("GET", "/v2/things") == (404, {"detail": "not found"})


def test_http_error_with_text_body_is_cut_to_300_chars(arize_http):
    arize_http.add("GET", "/v2/things", 502, "x" * 1000)
    assert arize_rest.request("GET", "/v2/things") == (502, {"detail": "x" * 300})


@pytest.mark.parametrize(
    "error", [urllib.error.URLError(f"refused {KEY}"), TimeoutError(KEY), ConnectionResetError(KEY)]
)
def test_network_errors_give_status_0_without_the_key(arize_http, error):
    def fail(method, path, body):
        raise error

    arize_http.handler(fail)
    status, payload = arize_rest.request("GET", "/v2/things")
    assert (status, payload) == (0, {"detail": f"network error: {type(error).__name__}"})
    assert KEY not in json.dumps(payload)


def _page(items, cursor=None):
    return {"things": items, "pagination": {"next_cursor": cursor} if cursor else {}}


def _query(call) -> dict:
    return dict(urllib.parse.parse_qsl(urllib.parse.urlsplit(call.path).query))


def test_find_named_needs_an_exact_match_and_follows_the_cursor(arize_http):
    def pages(method, path, body):
        if "cursor=c2" in path:
            return 200, _page([{"id": "2", "name": "alpha"}])
        return 200, _page([{"id": "1", "name": "Alpha"}, {"id": "3", "name": "alpha-2"}], "c2")

    arize_http.handler(pages)
    found = arize_rest.find_named("/v2/things", "things", "alpha", params={"project_id": "p1"})
    assert found == {"id": "2", "name": "alpha"}
    first, second = (_query(call) for call in arize_http.calls)
    assert first == {"name": "alpha", "limit": "100", "project_id": "p1", "space_id": "test-space"}
    assert second == {**first, "cursor": "c2"}


def test_find_named_returns_none_when_nothing_matches(arize_http):
    arize_http.add("GET", "/v2/things", 200, _page([{"id": "1", "name": "Alpha"}]))
    assert arize_rest.find_named("/v2/things", "things", "alpha") is None
    assert len(arize_http.calls) == 1


def test_find_named_raises_on_a_failed_list(arize_http):
    arize_http.add("GET", "/v2/things", 403, {"detail": "forbidden"})
    with pytest.raises(RuntimeError, match=r"GET /v2/things failed \(HTTP 403\): forbidden"):
        arize_rest.find_named("/v2/things", "things", "alpha")


@pytest.mark.parametrize("body", ["<html>proxy page</html>", "x" * 500])
def test_non_json_success_body_returns_status_zero(arize_http, body) -> None:
    arize_http.add("GET", "/v2/projects", 200, body)
    status, payload = arize_rest.request("GET", "/v2/projects")
    assert status == 0
    assert payload == {"detail": "invalid JSON in HTTP 200 response"}
