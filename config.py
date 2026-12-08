"""Demo settings. Secrets stay in .env."""

# Recommended to use Doppler to manage secrets

GEMINI_MODEL = "gemini-3.5-flash-lite"

# Passed to register(project_name=...). Arize reads ARIZE_PROJECT_NAME only when
# this argument is omitted, and then the project is named "default".
PROJECT_NAME = "support-agent"
