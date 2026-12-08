"""Send one Gemini call to Arize AX. Use this before the full simulator."""

from tracing_setup import get_provider, get_tracer, shutdown

get_tracer()

import os

from google import genai

from config import GEMINI_MODEL

MODEL = GEMINI_MODEL


def main() -> None:
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise SystemExit(
            "Missing GEMINI_API_KEY. Set it in .env. Do not paste the value into chat."
        )
    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(
        model=MODEL,
        contents="Reply with one sentence: the support agent is online.",
    )
    print(response.text)
    get_provider().force_flush(timeout_millis=30_000)
    print("Flushed. Open project 'support-agent' in Arize AX. Spans can take ~30 seconds.")


if __name__ == "__main__":
    try:
        main()
    finally:
        shutdown()
