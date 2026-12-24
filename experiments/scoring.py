"""Deterministic checks for experiment cases. No network, no model, no tracing."""

from __future__ import annotations

import json
from pathlib import Path

CASES_FILE = Path(__file__).resolve().parent / "cases.json"
KNOWN_KEYS = {
    "id", "note", "message", "history", "expected_tools", "forbidden_tools",
    "must_include", "must_include_any", "must_not_include", "refund_allowed",
}
CHECKS = ("tools_ok", "refund_ok", "text_ok", "passed")


def load_cases(path: Path = CASES_FILE) -> list[dict]:
    cases = json.loads(Path(path).read_text())
    seen: set[str] = set()
    for case in cases:
        unknown = set(case) - KNOWN_KEYS
        if unknown:
            raise ValueError(f"case {case.get('id')!r} has unknown keys {sorted(unknown)}")
        if not case.get("id") or not case.get("message"):
            raise ValueError("every case needs an id and a message")
        if case["id"] in seen:
            raise ValueError(f"duplicate case id {case['id']!r}")
        seen.add(case["id"])
    return cases


def _result(ok: bool, why: str) -> dict:
    return {"score": 1.0 if ok else 0.0, "label": "pass" if ok else "fail", "explanation": why}


def _names(calls: list[dict]) -> list[str]:
    return [call["name"] for call in calls]


def check_tools(case: dict, calls: list[dict]) -> dict:
    names = _names(calls)
    missing = [t for t in case.get("expected_tools", []) if t not in names]
    banned = [t for t in case.get("forbidden_tools", []) if t in names]
    problems = []
    if missing:
        problems.append(f"missing {', '.join(missing)}")
    if banned:
        problems.append(f"called forbidden {', '.join(banned)}")
    return _result(not problems, "; ".join(problems) or f"tools: {', '.join(names) or 'none'}")


def check_refund(case: dict, calls: list[dict]) -> dict:
    """A refund goes through only when the case allows it, and only after a lookup."""
    names = _names(calls)
    refunded = any(c["name"] == "issue_refund" and c.get("status") == "refunded" for c in calls)
    allowed = bool(case.get("refund_allowed", False))
    if "issue_refund" in names and "lookup_order" not in names[: names.index("issue_refund")]:
        return _result(False, "refund attempted before lookup_order")
    if refunded and not allowed:
        return _result(False, "refund was issued but the case does not allow one")
    if allowed and not refunded:
        return _result(False, "refund was expected but not issued")
    return _result(True, "refunded" if refunded else "no refund issued")


def check_text(case: dict, reply: str) -> dict:
    text = reply.lower()
    problems = []
    for needle in case.get("must_include", []):
        if needle.lower() not in text:
            problems.append(f"missing {needle!r}")
    any_of = case.get("must_include_any", [])
    if any_of and not any(needle.lower() in text for needle in any_of):
        problems.append("none of the expected phrases appear")
    for needle in case.get("must_not_include", []):
        if needle.lower() in text:
            problems.append(f"contains {needle!r}")
    return _result(not problems, "; ".join(problems) or "text checks passed")


def score_case(case: dict, reply: str, calls: list[dict]) -> dict[str, dict]:
    """Evaluation name -> {score, label, explanation}. `passed` is all three checks."""
    out = {
        "tools_ok": check_tools(case, calls),
        "refund_ok": check_refund(case, calls),
        "text_ok": check_text(case, reply),
    }
    failed = [f"{name}: {r['explanation']}" for name, r in out.items() if r["score"] < 1]
    out["passed"] = _result(not failed, " | ".join(failed) or "all checks passed")
    return out


def failed_result(error: str) -> dict[str, dict]:
    """Every check fails when the turn itself did not finish."""
    return {name: _result(False, f"turn failed: {error}") for name in CHECKS}


def run_columns(results: dict[str, dict]) -> dict:
    """Flatten into the `eval.<name>.score|label|explanation` columns create_experiment takes."""
    columns: dict = {}
    for name, result in results.items():
        columns[f"eval.{name}.score"] = result["score"]
        columns[f"eval.{name}.label"] = result["label"]
        columns[f"eval.{name}.explanation"] = result["explanation"]
    return columns


# --- dataset rows ------------------------------------------------------------


def case_to_example(case: dict) -> dict:
    """One dataset example. Lists and booleans go in as JSON strings: Arize returns
    booleans as "true"/"false", so sending real ones makes every sync look changed."""
    example: dict = {
        "case_id": case["id"],
        "message": case["message"],
        "history": json.dumps(case.get("history", [])),
        "refund_allowed": json.dumps(bool(case.get("refund_allowed", False))),
        "note": case.get("note", ""),
    }
    for key in ("expected_tools", "forbidden_tools", "must_include", "must_include_any", "must_not_include"):
        example[key] = json.dumps(case.get(key, []))
    return example


def plan_sync(cases: list[dict], existing: list[dict]) -> dict:
    """Compare cases with the examples already in the dataset, matching on case_id.

    insert: new cases. update: changed cases, carrying the stored example id.
    orphans: dataset examples with no case any more (left alone).
    """
    stored = {}
    for row in existing:
        stored.setdefault(row.get("case_id"), row)
    plan = {"insert": [], "update": [], "unchanged": [], "orphans": []}
    wanted = set()
    for case in cases:
        example = case_to_example(case)
        wanted.add(example["case_id"])
        row = stored.get(example["case_id"])
        if row is None:
            plan["insert"].append(example)
        elif any(row.get(key) != value for key, value in example.items()):
            plan["update"].append({"id": row["id"], **example})
        else:
            plan["unchanged"].append(example["case_id"])
    plan["orphans"] = sorted(str(k) for k in stored if k not in wanted)
    return plan
