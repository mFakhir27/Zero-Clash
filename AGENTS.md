# AGENTS.md — ZeroClash Persistent Development Instructions

## PROJECT
ZeroClash — AI-powered operational scheduling and disruption management agent.

## MISSION
Help organizations add, modify and repair schedules when people, activities, rooms, equipment or availability change.

## INITIAL DEMONSTRATION
A synthetic Pakistani BSCS university Computer Science department (`BSCS-2A`, `BSCS-4A`, `BSCS-6A`, 5 Pakistani faculty including 2 visiting faculty, and rooms `LH-101`, `LH-102`, `LAB-A`, `LAB-B`, `SEM-201`).

## TECHNOLOGY
- Python 3.11
- Streamlit
- Google Gemini Developer API via Google AI Studio using the `google-genai` SDK and Interactions API (API-key auth only; **never** Vertex AI)
- Google OR-Tools CP-SAT
- Google Cloud Firestore
- Google Cloud Run, Cloud Build & Secret Manager
- Pytest

## ENGINEERING RULES
1. Python owns all business logic.
2. Gemini interprets natural-language instructions (English and Roman Urdu) and calls approved application tools via the Interactions API (gracefully resetting expired server-side `previous_interaction_id` state).
3. OR-Tools performs actual schedule optimization.
4. Every proposed schedule must pass independent deterministic validation.
5. Existing activities must be preserved by default.
6. ADD must not move existing activities.
7. UPDATE must only modify the requested activity unless permission is granted.
8. REPAIR may move other activities only with explicit permission.
9. Autonomous execution is the default mode, where Python deterministically commits validated proposals that respect movement-authorization boundaries via `SchedulerService.approve_proposal()`; optional Human Approval mode must always remain supported and wait for explicit human approval before commit.
10. Never let the LLM directly write unverified schedule data.
11. Maintain schedule revisions and change history.
12. Reject stale proposals when the active schedule revision changes.
13. Use synthetic data for the demonstration.
14. Support local development without Google Cloud credentials.
15. Keep all API keys and credentials out of source code.
16. Never block judges behind a hidden password; use a per-session Gemini rate limit (e.g., 25 calls/session) or clearly displayed demo access code.

## SOLVER RULES

### Hard Constraints
- No overlapping assignments for the same person.
- No overlapping room/resource allocations.
- No overlapping activities for the same group.
- Respect resource capacity and type.
- Respect availability, operating hours, activity duration, and explicit slot bounds (`start_slot + duration_slots <= 20`).
- Enforce a department-wide **Friday 13:00–14:30 Jumma prayer break** (slots `10`, `11`, `12` on Friday) where no activities may be scheduled.

### Soft Constraints (Two-Stage Lexicographic Optimization)
- **Stage 1**: Minimize the number of existing activities moved.
- **Stage 2**: Fix the minimum moved count from Stage 1 and optimize preferred days/times and preferred resources.
- Split the solver timeout cleanly across both stages.

Treat solver statuses correctly. Never call an `UNKNOWN` result proven infeasible.

## DEVELOPMENT RULES
- Use type hints.
- Use Pydantic for structured request validation.
- Keep the solver independent of Streamlit.
- Keep database operations in a repository layer.
- Write automated tests.
- Explain changes before implementing major phases.
- Run tests after implementation.
- Never claim that something works without testing it.
