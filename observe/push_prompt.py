"""Put the support agent's system prompt in Arize Prompt Hub and label it.

    doppler run -- uv run python observe/push_prompt.py --dry-run
    doppler run -- uv run python observe/push_prompt.py                       # baseline -> production
    doppler run -- uv run python observe/push_prompt.py --source candidate --label staging

The prompt is `support-agent-system`. Safe to re-run: a prompt that exists is reused,
a version with the same text is reused, and a label is only moved when it points
somewhere else. The version has the system prompt plus a user message `{message}`, so the
Playground and Prompt Learning can fill it from the `message` column of the
`support-agent-cases` dataset. The format is F_STRING, which is why the prompt text
must not contain braces (tests check this). The agent reads only the system message,
and only when ARIZE_PROMPT_LABEL is set.
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.parse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv

load_dotenv(ROOT / ".env")

from agent import prompts
from config import GEMINI_MODEL
from observe import arize_rest

# The prompt API has no GEMINI provider. Gemini models sit under VERTEX_AI.
PROVIDER = "VERTEX_AI"


def version_body(text: str, source: str) -> dict:
    return {
        "commit_message": f"{source} system prompt from agent/prompts.py",
        "input_variable_format": "F_STRING",
        "provider": PROVIDER,
        "model": GEMINI_MODEL,
        "messages": [{"role": "SYSTEM", "content": text}, {"role": "USER", "content": "{message}"}],
        "invocation_params": {"temperature": 0.2},
    }


def system_text(version: dict) -> str:
    return next((m.get("content") or "" for m in version.get("messages", []) if str(m.get("role")).upper() == "SYSTEM"), "")


def plan(text: str, label: str, prompt: dict | None, versions: list[dict]) -> str:
    """create_prompt, create_version, set_label, or nothing."""
    if prompt is None:
        return "create_prompt"
    match = next((v for v in versions if system_text(v).strip() == text.strip()), None)
    if match is None:
        return "create_version"
    return "nothing" if label in (match.get("labels") or []) else "set_label"


def main() -> int:
    parser = argparse.ArgumentParser(description="Push the system prompt to Arize Prompt Hub")
    parser.add_argument("--source", choices=sorted(prompts.VARIANTS), default="baseline")
    parser.add_argument("--label", default="production")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    text = prompts.VARIANTS[args.source]
    send = arize_rest.request
    name = prompts.PROMPT_NAME
    space = arize_rest.space_id()

    try:
        prompt = arize_rest.find_named("/v2/prompts", "prompts", name, send)
        versions: list[dict] = []
        if prompt:
            status, payload = send("GET", f"/v2/prompts/{urllib.parse.quote(prompt['id'], safe='')}/versions?limit=100")
            if status != 200:
                raise RuntimeError(f"listing versions failed (HTTP {status}): {arize_rest._detail(payload)}")
            versions = payload.get("prompt_versions", [])
        action = plan(text, args.label, prompt, versions)
        print(f"prompt {name}: {'exists' if prompt else 'missing'}; next step: {action}")
        if args.dry_run:
            if action != "nothing":
                body = {"space_id": "<space id>", "name": name, "version": version_body(text, args.source)}
                print(json.dumps(body if action == "create_prompt" else body["version"], indent=2))
                print(f'then PUT /v2/prompt-versions/<version id>/labels {{"labels": ["{args.label}"]}}')
            return 0

        version_id = None
        if action == "create_prompt":
            status, created = send("POST", "/v2/prompts", {"space_id": space, "name": name, "version": version_body(text, args.source)})
            if status not in (200, 201):
                raise RuntimeError(f"create prompt failed (HTTP {status}): {arize_rest._detail(created)}")
            version_id = created["version"]["id"]
        elif action == "create_version":
            status, created = send("POST", f"/v2/prompts/{urllib.parse.quote(prompt['id'], safe='')}/versions", version_body(text, args.source))
            if status not in (200, 201):
                raise RuntimeError(f"create version failed (HTTP {status}): {arize_rest._detail(created)}")
            version_id = created["id"]
        elif action == "set_label":
            version_id = next(v["id"] for v in versions if system_text(v).strip() == text.strip())
        if version_id:
            status, labelled = send("PUT", f"/v2/prompt-versions/{urllib.parse.quote(version_id, safe='')}/labels", {"labels": [args.label]})
            if status != 200:
                raise RuntimeError(f"set label failed (HTTP {status}): {arize_rest._detail(labelled)}")
        print(f"done: label {args.label} -> version {version_id or '(already set)'}")
    except RuntimeError as exc:
        print(f"error: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
