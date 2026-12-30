"""The Arize setup scripts: evaluators, Prompt Hub, dashboard and monitors."""

from __future__ import annotations

import pytest

from agent import prompts
from observe import push_prompt, setup_evals
from observe import setup_observability as so


def test_eval_and_prompt_builders() -> None:
    assert set(setup_evals.TRACE_VARIABLES) >= set(setup_evals.template_variables(setup_evals.GROUNDED_TEMPLATE))
    assert set(setup_evals.TRACE_VARIABLES) >= set(setup_evals.template_variables(setup_evals.REFUND_TEMPLATE))
    assert set(setup_evals.TRACE_VARIABLES) >= set(setup_evals.template_variables(setup_evals.ESCALATION_TEMPLATE))
    assert setup_evals.REFUND_CHOICES == {"followed": 1, "violated": 0, "not_applicable": 1}
    assert setup_evals.GROUNDED_CHOICES == {"grounded": 1, "ungrounded": 0}
    assert setup_evals.ESCALATION_CHOICES == {"handled": 1, "bounced": 0, "not_applicable": 1}
    assert "bounced" in setup_evals.ESCALATION_TEMPLATE and "escalate_to_support" in setup_evals.ESCALATION_TEMPLATE

    ids = {"grounded_reply": "e1", "refund_policy": "e2"}
    body = setup_evals.trace_task_body("proj", ids, 0.25)
    assert body["sampling_rate"] == 0.25 and body["is_continuous"] and body["type"] == "TEMPLATE_EVALUATION"
    assert body["query_filters"]["expression"] == "A AND B" and "project_id" in body and "query_filter" not in body
    filters = {f["id"]: f["filter"] for f in body["query_filters"]["filters"]}
    assert "'AGENT'" in filters["A"] and "!= 'experiment'" in filters["A"] and "'TOOL'" in filters["B"]
    for evaluator in body["evaluators"]:
        for mapping in evaluator["query_mappings"]:
            assert mapping["query_ids"] == [setup_evals.TRACE_VARIABLES[mapping["variable_name"]][0]]
            assert mapping["attribute_path"].startswith("attributes.")
    escalation = setup_evals.escalation_task_body("proj", "e4", 0.25)
    assert escalation["name"] == setup_evals.ESCALATION_TASK and escalation["name"] != setup_evals.TRACE_TASK
    assert escalation["query_filters"]["expression"] == "A AND B" and escalation["evaluators"][0]["evaluator_id"] == "e4"
    assert {m["variable_name"] for m in escalation["evaluators"][0]["query_mappings"]} == set(setup_evals.template_variables(setup_evals.ESCALATION_TEMPLATE))
    session = setup_evals.session_task_body("proj", "e3", 0.1)
    assert session["query_filters"]["expression"] == "A" and session["evaluators"] == [{"evaluator_id": "e3"}]

    templates = [{"column_name": "session_resolution", "template": "{conversation}", "classification_choices": {"resolved": 1, "unresolved": 0}, "direction": "MAXIMIZE"}]
    config = setup_evals.session_config_from_template(templates)
    evaluator = setup_evals.evaluator_body("space", "session_resolution", config, "int1")
    template = evaluator["version"]["template_config"]
    assert template["data_granularity"] == "SESSION" and template["include_explanations"] is True
    assert template["llm_config"]["invocation_parameters"] == {"temperature": 0} and template["llm_config"]["ai_integration_id"] == "int1"
    with pytest.raises(RuntimeError):
        setup_evals.session_config_from_template([])

    # Existing span-level tasks get the experiment exclusion once, and trace tasks are left alone.
    task = {"query_filter": "\"attributes.openinference.span.kind\" = 'LLM'", "query_filters": None}
    patch = setup_evals.exclusion_patch(task)
    assert patch and "!= 'experiment'" in patch["query_filter"]
    assert setup_evals.exclusion_patch({"query_filter": patch["query_filter"]}) is None
    assert setup_evals.exclusion_patch({"query_filter": None, "query_filters": {"filters": []}}) is None

    # Prompt Hub push: create, reuse, relabel.
    text = "same text"
    version = {"id": "v1", "messages": [{"role": "SYSTEM", "content": text}], "labels": ["production"]}
    assert push_prompt.plan(text, "production", None, []) == "create_prompt"
    assert push_prompt.plan(text, "production", {"id": "p"}, [version]) == "nothing"
    assert push_prompt.plan(text, "staging", {"id": "p"}, [version]) == "set_label"
    assert push_prompt.plan("new text", "production", {"id": "p"}, [version]) == "create_version"
    body = push_prompt.version_body(text, "baseline")
    assert body["input_variable_format"] == "F_STRING" and body["messages"][0] == {"role": "SYSTEM", "content": text}
    assert body["messages"][1] == {"role": "USER", "content": "{message}"}


def test_monitor_window_update(monkeypatch) -> None:
    calls = []

    def fake_rest(method, path, body=None, timeout=30.0):
        calls.append((method, path, body))
        if method == "GET":
            return 200, {"monitors": [{"id": "m1", "name": "Tool span error rate", "evaluation_window_length_seconds": 3600}]}
        return 200, {}

    monkeypatch.setattr(so, "rest", fake_rest)
    body = so._tracing_monitor("proj", "Tool span error rate", "AVG", "attributes.tool.error_percent", 20.0, [])
    assert body["evaluation_window_length_seconds"] == 86400
    assert so.ensure_monitor_rest("proj", body, dry_run=True) == "m1"
    assert [c[0] for c in calls] == ["GET"]  # a dry run only reads
    calls.clear()
    assert so.ensure_monitor_rest("proj", body) == "m1"
    assert calls[-1][0] == "PATCH" and calls[-1][1] == "/v2/monitors/m1"
    assert calls[-1][2] == {"evaluation_window_length_seconds": 86400}
    calls.clear()
    done = {"monitors": [{"id": "m1", "name": "Tool span error rate", "evaluation_window_length_seconds": 86400}]}
    monkeypatch.setattr(so, "rest", lambda m, p, b=None, timeout=30.0: calls.append(m) or (200, done))
    so.ensure_monitor_rest("proj", body)
    assert calls == ["GET"]  # already 86400: no write


def _writes(arize_http):
    return [(c.method, c.path) for c in arize_http.calls if c.method != "GET"]


# --- push_prompt.main --------------------------------------------------------


def test_push_prompt_dry_run_only_reads(arize_http, run_main, capsys):
    arize_http.add("GET", "/v2/prompts?", 200, {"prompts": []})
    assert run_main(push_prompt, "--dry-run") == 0
    assert arize_http.calls and not _writes(arize_http)
    assert "next step: create_prompt" in capsys.readouterr().out


def test_push_prompt_creates_the_prompt_then_labels_it(arize_http, run_main):
    arize_http.add("GET", "/v2/prompts?", 200, {"prompts": []})
    arize_http.add("POST", "/v2/prompts", 201, {"id": "pr1", "version": {"id": "v1"}})
    arize_http.add("PUT", "/v2/prompt-versions/v1/labels", 200, {})
    assert run_main(push_prompt) == 0
    assert _writes(arize_http) == [("POST", "/v2/prompts"), ("PUT", "/v2/prompt-versions/v1/labels")]
    created, labelled = arize_http.calls[-2:]
    assert created.body["space_id"] == "test-space" and created.body["name"] == prompts.PROMPT_NAME
    assert created.body["version"]["messages"][0]["content"] == prompts.BASELINE
    assert labelled.body == {"labels": ["production"]}


def test_push_prompt_reports_a_failed_create(arize_http, run_main, capsys):
    arize_http.add("GET", "/v2/prompts?", 200, {"prompts": []})
    arize_http.add("POST", "/v2/prompts", 500, {"detail": "boom"})
    assert run_main(push_prompt) == 1
    assert "create prompt failed (HTTP 500)" in capsys.readouterr().out


# --- setup_evals.main --------------------------------------------------------


def _eval_routes(arize_http):
    arize_http.add(
        "GET",
        "/v2/ai-integrations",
        200,
        {"ai_integrations": [{"id": "int1", "name": "Gemini 1", "provider": "GEMINI"}]},
    )
    arize_http.add("GET", "/v2/projects?", 200, {"projects": [{"id": "proj-1", "name": "support-agent"}]})
    template = {
        "column_name": "session_resolution",
        "template": "{conversation}",
        "classification_choices": {"resolved": 1, "unresolved": 0},
    }
    arize_http.add("GET", "/v2/evaluator-templates", 200, {"evaluator_templates": [template]})
    arize_http.add("GET", "/v2/evaluators?", 200, {"evaluators": []})
    arize_http.add("GET", "/v2/tasks?", 200, {"tasks": []})


def test_setup_evals_dry_run_only_reads(arize_http, run_main, capsys):
    _eval_routes(arize_http)
    assert run_main(setup_evals, "--dry-run") == 0
    assert not _writes(arize_http)
    printed = capsys.readouterr().out
    for name in ("grounded_reply", "refund_policy", "escalation_handoff", "session_resolution",
                 setup_evals.TRACE_TASK, setup_evals.ESCALATION_TASK, setup_evals.SESSION_TASK):
        assert f"would create: {name}" in printed
    assert "test-space" not in printed


@pytest.mark.parametrize("flag", ["--sampling", "--session-sampling"])
@pytest.mark.parametrize("value", ["0", "1.5", "-0.1"])
def test_setup_evals_rejects_sampling_outside_range(arize_http, run_main, flag, value):
    with pytest.raises(SystemExit, match="sampling must be above 0"):
        run_main(setup_evals, "--dry-run", flag, value)
    assert not arize_http.calls


# --- setup_observability.main ------------------------------------------------


def test_setup_observability_dry_run_writes_nothing(arize_http, run_main, capsys):
    space = {
        "id": "sp1",
        "name": "demo",
        "models": {"edges": [{"node": {"id": "m1", "name": "support-agent"}}]},
        "dashboards": {"edges": []},
    }
    arize_http.add("POST", "/graphql", 200, {"data": {"viewer": {"spaces": {"edges": [{"node": space}]}}}})
    arize_http.add("GET", "/v2/dashboards", 200, {"dashboards": []})
    arize_http.add("GET", "/v2/monitors", 200, {"monitors": []})
    run_main(so, "--dry-run")
    # GraphQL is always a POST; it may only query. Every REST call is a GET.
    graphql = [c for c in arize_http.calls if c.path == "/graphql"]
    assert graphql and all("mutation" not in c.body["query"].lower() for c in graphql)
    assert all(c.method == "GET" for c in arize_http.calls if c.path != "/graphql")
    printed = capsys.readouterr().out
    assert "would create dashboard" in printed and printed.count("would create monitor") == 2
