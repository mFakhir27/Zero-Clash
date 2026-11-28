# ZeroClash

AI-powered operational scheduling and disruption management agent using Python 3.11, OR-Tools CP-SAT, Google Gemini Developer API (`google-genai`), Streamlit, and Google Cloud Firestore.

## Local Setup (Windows PowerShell)

Run all commands from the repository root using relative paths:

1. Create `.env` from the example template:
   ```powershell
   Copy-Item .env.example .env
   ```

2. Install the package and development dependencies into `.venv`:
   ```powershell
   .\.venv\Scripts\pip.exe install -e ".[dev]"
   ```

3. Verify configuration loading and run tests:
   ```powershell
   .\.venv\Scripts\python.exe -c "from zeroclash.config import get_settings; print(get_settings())"
   .\.venv\Scripts\pytest.exe -v
   ```

## Environment Variables

- `GEMINI_API_KEY`: Google AI Studio API key (leave blank to run local deterministic tests/forms without Gemini).
- `GEMINI_MODEL`: Gemini Developer API model name (default: `gemini-3.8-flash`).
- `GCP_PROJECT_ID`: Google Cloud project ID (only needed once Firestore / Cloud Run phases are enabled).
- `ZEROCLASH_STORAGE`: `local` (default) or `firestore`.
- `ZEROCLASH_LOCAL_DB_PATH`: Local JSON file path for schedule revisions (default: `data/schedule_store.json`).
- `MAX_GEMINI_CALLS_PER_SESSION`: Per-session Gemini request cap for live demos (default: `25`).
- `DEMO_ACCESS_CODE`: Optional access code; leave empty for frictionless live judging via the per-session rate limit.
