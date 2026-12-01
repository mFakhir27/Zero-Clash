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

## Run the App

```powershell
.\.venv\Scripts\python.exe -m streamlit run src/zeroclash/ui/app.py
```

## Finding Your Way Around

The app has four sections. **Overview** opens first.

| Section | What you do there |
|---|---|
| **Overview** | Type a request in English or Roman Urdu in **Ask ZeroClash** (needs `GEMINI_API_KEY`) or fill an example, start your own institution with **Create New Institution**, and check the workspace status. |
| **Setup** | Start a blank institution or load a sample college or university. Four steps: **1. Institution**, **2. Sections**, **3. Teachers, Rooms & Subjects**, **4. Review & Create**. |
| **Timetable** | **Weekly View** (filters, room-size filter under **More filters**, **Run Diagnostic**), **Generate**, **Catalog**, and **History & Export** (revision history, CSV and printable HTML). |
| **Operations** | **Report an Incident** for checked recovery options, or **Manual Changes** to add, update or repair one class. |

The sidebar holds **Approval mode** and **Authorize moving unrelated classes**, which apply
across the app. **Reset & demo data** clears placements or loads the BSCS demo (each asks you
to confirm). **Example requests (demo)** appears only for the demo workspace. A change waiting
for your approval is shown above all four sections, where you can approve or reject it.

## Colleges and Universities

One engine (OR-Tools CP-SAT plus an independent validator) serves both. One institution is
active at a time; this is **not** multi-tenant. The shipped BSCS department loads as a demo.

To build a new institution without a Gemini key:

1. Click **Create New Institution** on **Overview** (or *Create Blank Institution* at the top of **Setup**). In **1. Institution**, save the type, name, working days, hours and breaks with *Save Institution Profile*.
2. **Setup > 2. Sections**: add sections with student counts.
3. **Setup > 3. Teachers, Rooms & Subjects**: add instructors, rooms, and subject requirements. Availability must be stated.
4. **Setup > 4. Review & Create**: confirm replacement if asked, then click *Create Institution Workspace*.
5. **Timetable > Generate**: click *Generate Complete Timetable*, then see the result in **Timetable > Weekly View**.
6. **Operations > Report an Incident**: choose the incident type. For absences, unavailable rooms or equipment, and timetable conflicts, click *Find Recovery Options*, review the verified options, and click *Commit Option* on one. For an extra class or guest lecture, click *Schedule Without Moving Existing Classes*; it follows your approval mode. While recovery options are open, **Timetable > Weekly View** previews one of them.

With `GEMINI_API_KEY` set, **Overview > Ask ZeroClash** can do the same from written instructions.
The agent can replace an existing institution only when you tick the authorization box, which
unticks after each request.

**Teacher substitution.** In autonomous mode the agent changes a teacher without asking only
when the subject permits automatic substitution (off by default), the replacement is on that
subject's approved list and is free, and a recorded weekly limit covers the new load.
Otherwise the change stays pending for an administrator. Human Approval mode always waits.
Grant permission in **Setup > 3. Teachers, Rooms & Subjects > Subject Assignments**; the agent
cannot grant it to itself. A recorded
weekly limit also applies to timetable generation. Weekly limits are entered when a
workspace is built.

**Backups.** Replacing an institution (or loading the demo over it) first writes
`schedule_store.backup-<timestamp>.json` beside the data file. To restore, stop the app and
copy that file over `data/schedule_store.json`.

**Limits.** The grid is fixed half-hour slots from 08:00 to 18:00. The forms apply one time
range to the selected days. Editing a created institution means loading it into the draft and
recreating it, which clears the timetable and assigns new IDs. Container storage under `/tmp`
does not survive a restart.

## Environment Variables

- `GEMINI_API_KEY`: Google AI Studio API key (leave blank to run local deterministic tests/forms without Gemini).
- `GEMINI_MODEL`: Gemini Developer API model name (default: `gemini-3.8-flash`).
- `GCP_PROJECT_ID`: Google Cloud project ID (only needed once Firestore / Cloud Run phases are enabled).
- `ZEROCLASH_STORAGE`: `local` (default) or `firestore`.
- `ZEROCLASH_LOCAL_DB_PATH`: Local JSON file path for schedule revisions (default: `data/schedule_store.json`).
- `MAX_GEMINI_CALLS_PER_SESSION`: Per-session Gemini request cap for live demos (default: `25`).
- `DEMO_ACCESS_CODE`: Optional access code; leave empty for frictionless live judging via the per-session rate limit.
