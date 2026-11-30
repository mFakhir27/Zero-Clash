# Agentic Runtime — Current State and Exact Changes Needed

Written during Milestone 1a + 1b from a direct reading of
[`src/zeroclash/agent/runtime.py`](../src/zeroclash/agent/runtime.py),
[`tools.py`](../src/zeroclash/agent/tools.py) and
[`session.py`](../src/zeroclash/agent/session.py). No runtime code was changed in
1a/1b beyond propagating co-instructors and catalog additions.

## 1. Correction to a common assumption

**The loop is already multi-step.** `run_turn()` is a `while True` at
`runtime.py:572` that keeps calling the model for as long as the model keeps
emitting `function_call` steps, feeding each tool result back as a
`function_result` (with `is_error: true` on failure) before the next round. It is
bounded by three explicit limits set in `__init__`:

| Limit | Default | Effect when hit |
|---|---|---|
| `max_model_rounds_per_turn` | 10 | aborts the turn, `final_error_category="model_round_limit"` |
| `max_tool_calls_per_turn` | 8 | aborts the turn, `final_error_category="tool_loop_limit"` |
| `max_mutations_per_turn` | 4 | tool returns `MutationLimitExceededError`, turn continues |

So `get_schedule_overview -> propose_add -> observe -> recover -> report` already
works in one turn, and the Amal Academy acceptance test exercises exactly that.
What is missing is not the loop — it is **goal state**. The loop terminates when
the *model* stops asking for tools, and nothing in Python knows whether the
user's objective was actually achieved. That is the real gap.

## 2. What exists today

| Capability | Status | Where |
|---|---|---|
| Bounded multi-step tool execution | **Present** | `runtime.py:572-778` |
| Tool-result inspection / feedback | **Present** | `function_result` steps, `is_error` flag |
| Model-side replanning after a failure | **Present** | errors are returned as data, not raised |
| Transport retry + model fallback | **Present** | `client.py` `execute_with_retry`, 503/429 classification |
| Expired `previous_interaction_id` recovery | **Present** | `classify_gemini_error`, stateless full-history replay |
| Per-turn idempotency | **Present** | `call_id` cache + canonical mutation fingerprint |
| Authorization boundary | **Present** | `_find_displaced_unrelated_activity_ids` + `approve_proposal` |
| Outcome verification (schedule) | **Present** | OR-Tools -> independent validator -> fingerprint -> commit |
| Accurate execution trace | **Present** | `AgentExecutionTrace`, 30+ fields, no secrets |
| Goal decomposition / plan object | **Absent** | — |
| Objective-completion check | **Absent** | loop ends on model silence |
| Clarification detection | **Fragile** | `"?" in final_text and no proposal` (`runtime.py:654`) |
| Semantic retry (re-solve on INFEASIBLE) | **Absent** | only transport retry exists |
| Durable execution state | **Absent** | `AgentSessionState` lives only in `st.session_state` |
| Resuming an unfinished workflow | **Absent** | no persisted plan to resume |
| Event-driven incident intake | **Absent** | every turn starts from a user message |

## 3. Exact changes for Milestone 2

Dependency-ordered. Each is small and additive; none requires a new dependency
or an agent framework.

1. **`src/zeroclash/agent/plan.py`** *(new, ~120 lines)*
   `TurnObjective` and `PlanStep` Pydantic models: `objective_text`,
   `steps: list[PlanStep]`, each with `kind` (`inspect` / `mutate` / `verify` /
   `ask`), `status` (`pending` / `done` / `blocked`), `tool_name`, `evidence`
   (the `call_id` and committed revision that satisfied it). Pure data — no
   control flow, no LLM calls.

2. **`src/zeroclash/agent/session.py`**
   Add `objective: TurnObjective | None` and `resume_token: str | None` to
   `AgentSessionState`. It is already a Pydantic model, so it serializes for free.

3. **`src/zeroclash/repository/base.py` + `local_json.py`**
   `save_agent_session(state)` / `load_agent_session(session_id)` and a
   `agent_sessions: dict[str, AgentSessionState]` field on `_LocalStoreDocument`,
   with `schema_version` 2 -> 3 and a `migrate_if_needed()` branch. This is what
   makes state survive a Streamlit rerun or a Cloud Run instance swap, and it is
   the prerequisite for resuming anything.

4. **`src/zeroclash/agent/runtime.py`** — four surgical edits:
   - **Replace the clarification heuristic.** Delete the `"?" in final_text`
     test and set `status="clarification_needed"` only when a tool returned a
     clarification payload. Add `"clarification_required": True` to the
     `ScheduleValidationError` payloads that ask a question (the availability
     question added in 1b is already shaped for this), and key the status off
     that flag.
   - **Add an objective-completion gate.** Before returning `completed`, check
     `session.objective`: if any `PlanStep` is still `pending` and the limits are
     not exhausted, append a Python-authored `function_result`-style nudge
     naming the outstanding step and continue the loop instead of returning.
     Cap the nudges (2) so it can never spin.
   - **Add semantic retry.** On an `INFEASIBLE` mutation whose request carried
     *soft* preferences, retry once with the preferences dropped and report both
     attempts. Never relax a hard constraint — that stays prohibited.
   - **Replace `partial_completion: bool`** with
     `completion: Literal["complete", "partial", "blocked", "clarification"]`
     derived from the plan, and keep the bool as a computed property so existing
     tests and UI badges keep working.

5. **`src/zeroclash/agent/prompts.py`**
   One short block instructing the model to restate the objective as numbered
   steps before its first mutating call, and to declare explicitly when it
   believes the objective is complete.

6. **`src/zeroclash/ui/view_models.py` + `tabs.py`**
   Render the plan with per-step status in the Co-Pilot trace strip.

**Tests** (`tests/test_agent_plan.py`, new): plan survives a repository
round-trip; a turn with an unfinished step is nudged rather than closed; the
nudge is capped; clarification status comes from the tool flag and not from a
question mark; semantic retry drops only soft preferences and never a hard one;
an interrupted turn resumes from its persisted plan.

## 4. Agent Skills integration design (for Milestone 3+)

Skills are **prompt fragments selected by Python**, not a framework. The
authorization boundary does not move: a skill can only ask for the same five
approved tools, every mutation still goes through OR-Tools, the independent
validator, and `approve_proposal()`.

Proposed shape:

```
src/zeroclash/agent/skills/
  __init__.py              # registry: name -> SkillDefinition
  autonomous-scheduling/SKILL.md
  incident-intake/SKILL.md
  impact-analysis/SKILL.md
  disruption-recovery/SKILL.md
  alternative-planning/SKILL.md
  verification-and-commit/SKILL.md
  notification-and-escalation/SKILL.md
```

```python
class SkillDefinition(BaseModel):
    name: str                      # "disruption-recovery"
    description: str               # one line, used for selection
    trigger_keywords: tuple[str, ...]
    allowed_tools: frozenset[str]  # MUST be a subset of APPROVED_TOOL_NAMES
    instructions: str              # body of SKILL.md
```

Rules that keep this safe:

- **Python selects, the model does not.** `select_skills(user_message)` does
  deterministic keyword/intent matching and appends at most two skill bodies to
  the system instruction for that turn. A skill is never loaded because the model
  asked for it.
- **`allowed_tools` can only narrow.** Validated at import time against
  `APPROVED_TOOL_NAMES`; `AgentToolExecutor` intersects it with its own
  allowlist, so a skill can restrict the tool surface but never widen it.
  `FORBIDDEN_MUTATION_TOOL_NAMES` is unaffected.
- **No skill carries authorization.** `allow_move_others_authorized`,
  `replace_existing`, and the Human Approval mode boundary stay where they are,
  in Python and in the UI. A `SKILL.md` asserting otherwise changes nothing.
- **Skill text is instruction, never data.** Skill bodies ship in the repository
  and are reviewed like code. Nothing read from a schedule, a proposal, or a tool
  result is ever loaded as a skill.

Only `autonomous-scheduling` and `verification-and-commit` describe behavior that
exists today; the other five depend on Milestones 3–4 and should not ship as
empty promises. Build the registry and those two first.

## 5. Honest status

Milestones 1a and 1b make co-teaching and atomic catalog additions real,
enforced twice, and atomic. They do **not** make ZeroClash fully autonomous:
there is no goal decomposition, no durable execution state, no incident intake,
and no alternative planning yet. The loop is genuinely multi-step and bounded;
the objective it is pursuing is not yet represented in Python.
