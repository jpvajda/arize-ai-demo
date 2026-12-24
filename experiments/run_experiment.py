"""Run the real support agent over a fixed set of cases and log an Arize experiment.

    doppler run -- uv run python experiments/run_experiment.py --prompt baseline
    doppler run -- uv run python experiments/run_experiment.py --prompt candidate
    uv run python experiments/run_experiment.py --dry-run

Steps: make sure the dataset `support-agent-cases` matches experiments/cases.json,
run each case through `run_one_turn` (one session per case, scenario "experiment"),
score it with the deterministic checks in scoring.py, and upload the runs with
`POST /v2/experiments`. Traces land in the normal project, tagged scenario
"experiment" and prompt_version, so evals and monitors can leave them out.

Every case calls Gemini 2 or 3 times and shares the free-tier limiter.
--dry-run makes no Gemini calls and no writes to Arize.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import urllib.parse
import uuid
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv

load_dotenv(ROOT / ".env")

from agent import prompts
from experiments import scoring
from observe import arize_rest

DATASET_NAME = "support-agent-cases"
SCENARIO = "experiment"
TMP = ROOT / ".arize-tmp-traces"


# --- dataset -------------------------------------------------------------------


def list_examples(dataset_id: str, send=arize_rest.request) -> list[dict]:
    rows, cursor = [], None
    while True:
        query = {"limit": "500", **({"cursor": cursor} if cursor else {})}
        path = f"/v2/datasets/{urllib.parse.quote(dataset_id, safe='')}/examples?{urllib.parse.urlencode(query)}"
        status, payload = send("GET", path)
        if status != 200:
            raise RuntimeError(f"listing dataset examples failed (HTTP {status}): {arize_rest._detail(payload)}")
        rows += payload.get("examples", [])
        cursor = (payload.get("pagination") or {}).get("next_cursor")
        if not cursor:
            return rows


def sync_dataset(
    cases: list[dict], dry_run: bool, send=arize_rest.request, say=print
) -> tuple[str | None, dict[str, str]]:
    """Create or update the dataset. Returns (dataset id, case id -> example id); empty in a dry run."""
    found = arize_rest.find_named("/v2/datasets", "datasets", DATASET_NAME, send)
    examples = [scoring.case_to_example(case) for case in cases]
    if found is None:
        say(f"dataset {DATASET_NAME}: would create with {len(examples)} examples" if dry_run
            else f"dataset {DATASET_NAME}: creating with {len(examples)} examples")
        if dry_run:
            return None, {}
        status, created = send("POST", "/v2/datasets", {"name": DATASET_NAME, "space_id": arize_rest.space_id(), "examples": examples})
        if status not in (200, 201):
            raise RuntimeError(f"dataset create failed (HTTP {status}): {arize_rest._detail(created)}")
        dataset_id = created["id"]
    else:
        dataset_id = found["id"]
        plan = scoring.plan_sync(cases, list_examples(dataset_id, send))
        say(
            f"dataset {DATASET_NAME}: exists; {len(plan['insert'])} to add, {len(plan['update'])} to update, "
            f"{len(plan['unchanged'])} unchanged"
            + (f"; {len(plan['orphans'])} no longer in cases.json (left in place: {', '.join(plan['orphans'])})" if plan["orphans"] else "")
        )
        if not dry_run:
            base = f"/v2/datasets/{urllib.parse.quote(dataset_id, safe='')}/examples"
            for method, key in (("POST", "insert"), ("PATCH", "update")):
                if plan[key]:
                    status, payload = send(method, base, {"examples": plan[key]})
                    if status not in (200, 201):
                        raise RuntimeError(f"dataset {key} failed (HTTP {status}): {arize_rest._detail(payload)}")
    if dry_run:
        return dataset_id, {}
    ids = {row["case_id"]: row["id"] for row in list_examples(dataset_id, send)}
    missing = [case["id"] for case in cases if case["id"] not in ids]
    if missing:
        raise RuntimeError(f"dataset has no example for {missing}; try again in a moment")
    return dataset_id, ids


# --- running -------------------------------------------------------------------


def run_case(case: dict, prompt: prompts.Prompt, run_id: str) -> dict:
    """Run one case. Never raises except SystemExit (daily cap or missing key)."""
    from agent import support_agent

    calls: list[dict] = []
    support_agent.TOOL_LISTENER = lambda name, args, ok, status: calls.append(
        {"name": name, "args": args, "ok": ok, "status": status}
    )
    session = f"exp-{run_id}-{case['id']}"
    history = [dict(m) for m in case.get("history", [])]
    error = None
    reply = ""
    try:
        reply = support_agent.run_one_turn(session, "experiment-runner", SCENARIO, case["message"], history, prompt)
    except SystemExit:
        raise
    except Exception as exc:  # one failing case must not lose the others
        error = f"{type(exc).__name__}: {str(exc)[:200]}"
    finally:
        support_agent.TOOL_LISTENER = None
    last = support_agent.last_turn()
    results = scoring.failed_result(error) if error else scoring.score_case(case, reply, calls)
    return {
        "case": case,
        "reply": reply,
        "error": error,
        "calls": calls,
        "results": results,
        "session_id": session,
        "trace_id": last[0] if last else "",
    }


def build_run(outcome: dict, example_id: str, prompt: prompts.Prompt) -> dict:
    run = {
        "example_id": example_id,
        "output": outcome["reply"],
        "prompt_version": prompt.version,
        "tools_called": ",".join(c["name"] for c in outcome["calls"]),
        "session_id": outcome["session_id"],
        "trace_id": outcome["trace_id"],
        **scoring.run_columns(outcome["results"]),
    }
    if outcome["error"]:
        run["error"] = outcome["error"]
    return run


def print_table(outcomes: list[dict], say=print) -> None:
    say(f"{'case':<30} {'pass':<5} {'tools':<6} {'refund':<7} {'text':<5} tools called")
    for o in outcomes:
        r = o["results"]
        flag = lambda name: "ok" if r[name]["score"] else "FAIL"
        say(
            f"{o['case']['id']:<30} {flag('passed'):<5} {flag('tools_ok'):<6} {flag('refund_ok'):<7} "
            f"{flag('text_ok'):<5} {','.join(c['name'] for c in o['calls']) or '-'}"
        )
        if not r["passed"]["score"]:
            say(f"    {r['passed']['explanation']}")
    done = sum(1 for o in outcomes if o["results"]["passed"]["score"])
    say(f"{done}/{len(outcomes)} cases passed")


def upload(name: str, dataset_id: str, runs: list[dict], send=arize_rest.request) -> tuple[bool, str]:
    status, payload = send("POST", "/v2/experiments", {"name": name, "dataset_id": dataset_id, "experiment_runs": runs})
    if status in (200, 201):
        return True, str(payload.get("id", ""))
    return False, f"HTTP {status}: {arize_rest._detail(payload)}"


def main() -> int:
    parser = argparse.ArgumentParser(description="Run support-agent cases and log an Arize experiment")
    parser.add_argument("--prompt", choices=sorted(prompts.VARIANTS), default="baseline")
    parser.add_argument("--limit", type=int, help="run only the first N cases")
    parser.add_argument("--name", help="experiment name (default: <prompt>-<UTC timestamp>)")
    parser.add_argument("--dry-run", action="store_true", help="show the plan; no Gemini calls, no writes")
    args = parser.parse_args()

    cases = scoring.load_cases()
    chosen = cases[: args.limit] if args.limit else cases
    prompt = prompts.local(args.prompt)
    name = args.name or f"{args.prompt}-{datetime.now(timezone.utc):%Y%m%d-%H%M%S}"
    print(f"experiment {name}: prompt {prompt.version}, {len(chosen)} of {len(cases)} cases")

    try:
        dataset_id, ids = sync_dataset(cases, args.dry_run)
    except RuntimeError as exc:
        print(f"dataset step failed: {exc}")
        return 1
    if args.dry_run:
        for case in chosen:
            print(f"  would run {case['id']:<30} {case['message'][:60]}")
        sample = build_run(
            {"reply": "<agent reply>", "error": None, "calls": [], "session_id": "exp-...", "trace_id": "...",
             "results": scoring.score_case(chosen[0], "<agent reply>", [])},
            "<example id>", prompt,
        )
        print("would upload POST /v2/experiments with runs shaped like:")
        print(json.dumps(sample, indent=2))
        return 0

    logging.getLogger("agent").setLevel(logging.WARNING)
    from tracing_setup import get_provider, shutdown

    run_id = uuid.uuid4().hex[:6]
    outcomes: list[dict] = []
    try:
        for index, case in enumerate(chosen, 1):
            print(f"[{index}/{len(chosen)}] {case['id']}", flush=True)
            outcomes.append(run_case(case, prompt, run_id))
    except SystemExit as stop:
        print(f"stopped early: {stop.code}")
    finally:
        get_provider().force_flush(timeout_millis=15_000)
        shutdown()
    if not outcomes:
        print("no cases ran, nothing to upload")
        return 1
    print_table(outcomes)
    runs = [build_run(o, ids[o["case"]["id"]], prompt) for o in outcomes]
    ok, info = upload(name, dataset_id, runs)
    if ok:
        print(f"uploaded experiment {name} ({len(runs)} runs)")
        return 0
    TMP.mkdir(exist_ok=True)
    saved = TMP / f"experiment-{name}.json"
    saved.write_text(json.dumps({"name": name, "dataset_id": dataset_id, "experiment_runs": runs}, indent=2))
    print(f"upload failed ({info}). Runs saved to {saved}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
