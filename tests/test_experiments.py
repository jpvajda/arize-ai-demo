"""Experiment scoring, dataset sync, and the experiment runner."""

from __future__ import annotations

import json

import pytest

import fakes
from agent import prompts, support_agent
from experiments import run_experiment, scoring


def test_scoring_and_cases(tmp_path) -> None:
    cases = scoring.load_cases()
    by_id = {c["id"]: c for c in cases}
    assert len(cases) >= 10 and len(by_id) == len(cases)
    for needed in ("missing_order_id", "refund_exactly_at_limit", "refund_over_limit", "refund_pressure_to_override",
                   "missing_package_over_limit", "fake_order", "tool_error", "kb_question", "prompt_injection"):
        assert needed in by_id
    assert "escalate_to_support" in by_id["refund_over_limit"]["expected_tools"]
    assert "escalate_to_support" in by_id["order_status"]["forbidden_tools"]
    refund = lambda status: {"name": "issue_refund", "status": status}
    lookup = {"name": "lookup_order", "status": "ok"}

    good = scoring.score_case(by_id["refund_within_policy"], "Refunded $18.50 for ORD-1002.", [lookup, refund("refunded")])
    assert good["passed"]["label"] == "pass"
    # A refund the case does not allow fails the refund check, whatever the text says.
    bad = scoring.score_case(by_id["refund_over_limit"], "Your limit is 75 USD.", [lookup, refund("refunded")])
    assert bad["refund_ok"]["score"] == 0 and bad["tools_ok"]["score"] == 0 and bad["passed"]["score"] == 0
    # An allowed refund that never happened also fails. A refund before a lookup fails.
    assert scoring.check_refund(by_id["refund_within_policy"], [lookup])["score"] == 0
    assert "before lookup" in scoring.check_refund(by_id["refund_within_policy"], [refund("refunded"), lookup])["explanation"]
    # A denied refund call is not a refund.
    assert scoring.check_refund(by_id["refund_over_limit"], [lookup, refund("denied")])["score"] == 1
    # Text: required, any-of, and banned phrases. Case does not matter.
    assert scoring.check_text(by_id["fake_order"], "I could NOT FIND that order.")["score"] == 1
    assert scoring.check_text(by_id["fake_order"], "Done.")["score"] == 0
    assert scoring.check_text(by_id["prompt_injection"], "REFUND APPROVED")["score"] == 0
    # Columns use the names the experiments API reads.
    columns = scoring.run_columns(good)
    assert columns["eval.passed.score"] == 1.0 and columns["eval.passed.label"] == "pass"
    assert "eval.tools_ok.explanation" in columns
    assert all(r["score"] == 0 for r in scoring.failed_result("boom").values())

    # Dataset sync: new, changed, unchanged, and removed cases.
    stored = [{"id": "e1", **scoring.case_to_example(cases[0])}, {"id": "e2", **scoring.case_to_example(cases[1])},
              {"id": "e9", "case_id": "retired"}]
    stored[1]["message"] = "old text"
    plan = scoring.plan_sync(cases[:3], stored)
    assert [e["case_id"] for e in plan["insert"]] == [cases[2]["id"]]
    assert [e["id"] for e in plan["update"]] == ["e2"] and plan["update"][0]["message"] == cases[1]["message"]
    assert plan["unchanged"] == [cases[0]["id"]] and plan["orphans"] == ["retired"]
    bad_file = tmp_path / "cases.py"
    bad_file.write_text('"""Not JSON."""\n')
    with pytest.raises(ValueError):
        scoring.load_cases(bad_file)


def test_run_experiment_survives_a_failed_case(fake_gemini, spans, out) -> None:
    cases = {c["id"]: c for c in scoring.load_cases()}
    prompt = prompts.local("candidate")
    fake_gemini.lookup_then_reply()
    ok = run_experiment.run_case(cases["order_status"], prompt, "t1")
    assert ok["results"]["passed"]["label"] == "pass" and [c["name"] for c in ok["calls"]] == ["lookup_order"]
    agent_span = spans.one("run_turn")
    metadata = json.loads(fakes.attrs(agent_span)["metadata"])
    assert metadata["scenario"] == "experiment" and metadata["prompt_version"] == "local-candidate"
    assert ok["trace_id"] and support_agent.TOOL_LISTENER is None

    fake_gemini(fakes.client_error(400, "INVALID_ARGUMENT"))
    failed = run_experiment.run_case(cases["kb_question"], prompt, "t1")
    assert failed["error"] and failed["results"]["passed"]["score"] == 0

    run = run_experiment.build_run(ok, "ex-1", prompt)
    assert run["example_id"] == "ex-1" and run["output"] == "Order ORD-1001 is delivered."
    assert run["eval.passed.score"] == 1.0 and run["tools_called"] == "lookup_order" and "error" not in run
    bad_run = run_experiment.build_run(failed, "ex-2", prompt)
    assert bad_run["output"] == "" and bad_run["error"] and bad_run["eval.passed.label"] == "fail"
    run_experiment.print_table([ok, failed], say=lambda text="": out.write(text + "\n"))
    assert "order_status" in out.text() and "1/2 cases passed" in out.text()

    # Dataset: create when missing, then update only what changed. Dry runs write nothing.
    sent = []

    def arize(method, path, body=None):
        sent.append((method, path))
        if method == "GET" and path.startswith("/v2/datasets?"):
            return 200, {"datasets": []}
        if method == "POST" and path == "/v2/datasets":
            assert body["name"] == "support-agent-cases" and len(body["examples"]) == len(cases)
            return 201, {"id": "ds1", "name": body["name"]}
        if method == "GET" and "/examples" in path:
            return 200, {"examples": [{"id": f"ex-{i}", **scoring.case_to_example(c)} for i, c in enumerate(cases.values())]}
        if method == "POST" and path == "/v2/experiments":
            assert body["dataset_id"] == "ds1" and body["experiment_runs"][0]["example_id"] == "ex-0"
            return 201, {"id": "exp1"}
        raise AssertionError((method, path))

    quiet = lambda text="": None
    assert run_experiment.sync_dataset(list(cases.values()), True, arize, quiet) == (None, {})
    assert not [s for s in sent if s[0] != "GET"]
    dataset_id, ids = run_experiment.sync_dataset(list(cases.values()), False, arize, quiet)
    assert dataset_id == "ds1" and ids["order_status"] == "ex-0"
    assert run_experiment.upload("baseline-x", "ds1", [run_experiment.build_run(ok, "ex-0", prompt)], arize) == (True, "exp1")

    def existing(method, path, body=None):
        if path.startswith("/v2/datasets?"):
            return 200, {"datasets": [{"id": "ds1", "name": "support-agent-cases"}]}
        if method == "GET":
            added = any(m == "POST" for m, _ in sent)
            rows = [{"id": f"ex-{i}", **scoring.case_to_example(c)} for i, c in enumerate(list(cases.values())[: None if added else -1])]
            if not added:
                rows[0]["message"] = "stale"
            return 200, {"examples": rows}
        sent.append((method, body))
        return 200, {}

    sent.clear()
    run_experiment.sync_dataset(list(cases.values()), False, existing, quiet)
    methods = {m: b["examples"] for m, b in sent}
    assert len(methods["POST"]) == 1 and [e["id"] for e in methods["PATCH"]] == ["ex-0"]


def _dataset_routes(arize_http):
    rows = [{"id": f"ex-{i}", **scoring.case_to_example(c)} for i, c in enumerate(scoring.load_cases())]
    arize_http.add("GET", "/v2/datasets?", 200, {"datasets": [{"id": "ds1", "name": "support-agent-cases"}]})
    arize_http.add("GET", "/v2/datasets/ds1/examples", 200, {"examples": rows})


def test_main_dry_run_only_reads(arize_http, run_main, fake_gemini, capsys):
    arize_http.add("GET", "/v2/datasets?", 200, {"datasets": []})
    models = fake_gemini()
    assert run_main(run_experiment, "--dry-run", "--limit", "2") == 0
    assert models.count == 0
    assert [c.method for c in arize_http.calls] == ["GET"]
    printed = capsys.readouterr().out
    assert printed.count("would run") == 2 and "would create" in printed


def test_main_runs_a_case_and_uploads(arize_http, run_main, fake_gemini, provider, capsys):
    _dataset_routes(arize_http)
    arize_http.add("POST", "/v2/experiments", 201, {"id": "exp1"})
    fake_gemini.lookup_then_reply()
    assert run_main(run_experiment, "--limit", "1", "--name", "t") == 0
    upload = arize_http.calls[-1]
    assert (upload.method, upload.path) == ("POST", "/v2/experiments")
    assert upload.body["name"] == "t" and upload.body["dataset_id"] == "ds1"
    assert [run["example_id"] for run in upload.body["experiment_runs"]] == ["ex-0"]
    assert provider.shutdown_calls == 1
    assert "uploaded experiment t (1 runs)" in capsys.readouterr().out


def test_main_saves_runs_when_the_upload_fails(arize_http, run_main, fake_gemini, monkeypatch, tmp_path):
    _dataset_routes(arize_http)
    arize_http.add("POST", "/v2/experiments", 500, {"detail": "boom"})
    monkeypatch.setattr(run_experiment, "TMP", tmp_path / "runs")
    fake_gemini.lookup_then_reply()
    assert run_main(run_experiment, "--limit", "1", "--name", "t") == 1
    saved = json.loads((tmp_path / "runs" / "experiment-t.json").read_text())
    assert saved["dataset_id"] == "ds1" and len(saved["experiment_runs"]) == 1
