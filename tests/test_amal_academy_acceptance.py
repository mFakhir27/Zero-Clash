"""Milestone 1b acceptance gate: the Amal Academy request, end to end through the agent.

User request under test:

    "Add an Amal Academy Career Prep session. Its instructors are Miss Zainab and
     Miss Mahnoor, and it has 45 students."

Scope of this test, stated plainly: the Gemini model's own token output is SCRIPTED by a
fake Interactions client (there is no network call and no API key), exactly as the
existing agent tests do. What is genuinely exercised is everything downstream of the
model's decision: the approved tool contract, client_ref resolution, Python-generated
IDs, OR-Tools solving, the independent deterministic validator, the autonomous commit
path, atomicity, and the execution trace. The model's natural-language understanding is
represented by the tool calls a correct model would emit, not verified here.
"""

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from google.genai._gaos.google_genai import _add_output_properties_if_interaction
from google.genai._gaos.types.interactions import CreateModelInteraction, Interaction
import pytest

from zeroclash.agent import AgentSessionState, ZeroClashAgentRuntime
from zeroclash.config import Settings
from zeroclash.data import build_cs_department_seed
from zeroclash.domain import (
    JUMMA_BREAK_DAY,
    JUMMA_BREAK_SLOTS,
    DayOfWeek,
    OperationType,
    ProposalStatus,
    activity_instructor_ids,
)
from zeroclash.repository import LocalJsonRepository
from zeroclash.services import SchedulerService
from zeroclash.validator import validate_schedule

USER_REQUEST = (
    "Add an Amal Academy Career Prep session. Its instructors are Miss Zainab and "
    "Miss Mahnoor, and it has 45 students."
)

ACTIVITY_TITLE = "Amal Academy Career Prep"


def _sdk_interaction(
    *, interaction_id: str, status: str, steps: list[dict[str, Any]]
) -> Interaction:
    """Build an authentic SDK Interaction using google-genai's own schema and helpers."""
    parsed = Interaction.model_validate(
        {"id": interaction_id, "status": status, "steps": steps}
    )
    return _add_output_properties_if_interaction(parsed)


class _ScriptedInteractionsEndpoint:
    """Fake client.interactions that validates every request against the real SDK schema."""

    def __init__(self, handler) -> None:
        self._handler = handler
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Interaction:
        CreateModelInteraction.model_validate(kwargs)
        self.calls.append(kwargs)
        result = self._handler(len(self.calls), kwargs)
        if isinstance(result, Exception):
            raise result
        return result


class _FakeGeminiClient:
    """Controlled fake Developer API client; never touches the network."""

    def __init__(self, handler) -> None:
        self.vertexai = False
        self.interactions = _ScriptedInteractionsEndpoint(handler)
        self.models = SimpleNamespace(get=lambda model: {"name": model})


def _setup(tmp_path: Path, handler) -> tuple[
    LocalJsonRepository, SchedulerService, ZeroClashAgentRuntime, AgentSessionState
]:
    repo = LocalJsonRepository(tmp_path / "schedule_store.json")
    repo.initialize_if_empty(build_cs_department_seed())
    service = SchedulerService(repository=repo)
    settings = Settings(
        _env_file=None,
        gemini_api_key="test-fake-key-do-not-leak",
        gemini_model="gemini-4-hydrogen",
        max_gemini_calls_per_session=25,
    )
    runtime = ZeroClashAgentRuntime(
        scheduler_service=service,
        settings=settings,
        client=_FakeGeminiClient(handler),
        execution_mode="autonomous",
        sleep_fn=lambda _delay: None,
    )
    return repo, service, runtime, runtime.create_session()


def _overview_call(call_id: str) -> dict[str, Any]:
    return {"type": "function_call", "id": call_id, "name": "get_schedule_overview", "arguments": {}}


def _amal_add_arguments(
    *,
    zainab_availability: list[dict[str, Any]] | None = None,
    mahnoor_availability: list[dict[str, Any]] | None = None,
    use_default: bool = True,
) -> dict[str, Any]:
    """The arguments a correct model emits: client_refs only, never persistent IDs."""
    zainab: dict[str, Any] = {
        "client_ref": "zainab",
        "name": "Miss Zainab",
        "role": "visiting_faculty",
    }
    mahnoor: dict[str, Any] = {
        "client_ref": "mahnoor",
        "name": "Miss Mahnoor",
        "role": "visiting_faculty",
    }
    if zainab_availability is not None:
        zainab["availability"] = zainab_availability
    else:
        zainab["use_institution_default_availability"] = use_default
    if mahnoor_availability is not None:
        mahnoor["availability"] = mahnoor_availability
    else:
        mahnoor["use_institution_default_availability"] = use_default

    return {
        "title": ACTIVITY_TITLE,
        "person_ref": "zainab",
        "co_person_refs": ["mahnoor"],
        "group_ref": "amal_cohort",
        "duration_slots": 4,
        "required_resource_type": "lecture_hall",
        "catalog_additions": {
            "people": [zainab, mahnoor],
            "groups": [
                {
                    "client_ref": "amal_cohort",
                    "name": "Amal Academy Cohort",
                    "size": 45,
                    "use_institution_default_availability": True,
                }
            ],
        },
    }


# --------------------------------------------------------------------------- #
# Step 5: essential missing information is a question, never a guess
# --------------------------------------------------------------------------- #


def test_missing_availability_forces_a_clarification_and_changes_nothing(
    tmp_path: Path,
) -> None:
    """Without availability the tool refuses and the agent must relay the question."""
    captured: dict[str, Any] = {}

    def handler(idx: int, req: dict[str, Any]):
        if idx == 1:
            return _sdk_interaction(
                interaction_id="int_q1",
                status="requires_action",
                steps=[_overview_call("call_ov")],
            )
        if idx == 2:
            # The model omits availability because the user never stated it.
            arguments = _amal_add_arguments(use_default=False)
            for person in arguments["catalog_additions"]["people"]:
                person.pop("use_institution_default_availability", None)
            return _sdk_interaction(
                interaction_id="int_q2",
                status="requires_action",
                steps=[
                    {
                        "type": "function_call",
                        "id": "call_add_q",
                        "name": "propose_add",
                        "arguments": arguments,
                    }
                ],
            )
        if idx == 3:
            captured["tool_result"] = json.loads(req["input"][0]["result"])
            return _sdk_interaction(
                interaction_id="int_q3",
                status="completed",
                steps=[
                    {
                        "type": "model_output",
                        "content": [
                            {
                                "type": "text",
                                "text": (
                                    "Before I can schedule it: what are Miss Zainab's and Miss "
                                    "Mahnoor's available days and times? I can use the standard "
                                    "department hours (Mon-Fri 08:00-18:00, excluding the Friday "
                                    "Jummah break) if you confirm."
                                ),
                            }
                        ],
                    }
                ],
            )
        raise AssertionError("Unexpected extra model round.")

    repo, _, runtime, session = _setup(tmp_path, handler)
    before_state = repo.get_active_schedule().model_dump(mode="json")
    before_history = [e.model_dump(mode="json") for e in repo.list_history()]

    result = runtime.run_turn(USER_REQUEST, session)

    # The tool refused and explained what it needs; it did not invent availability.
    tool_result = captured["tool_result"]
    assert tool_result["ok"] is False
    assert tool_result["committed"] is False
    assert "never invents availability" in tool_result["error"]
    assert "use_institution_default_availability=true" in tool_result["error"]

    assert result.committed_revisions == []
    assert "available days and times" in result.assistant_message

    # Nothing whatsoever changed.
    assert repo.get_active_schedule().model_dump(mode="json") == before_state
    assert [e.model_dump(mode="json") for e in repo.list_history()] == before_history


# --------------------------------------------------------------------------- #
# Steps 1-16: the full accepted scenario
# --------------------------------------------------------------------------- #


def test_amal_academy_request_commits_one_complete_verified_revision(
    tmp_path: Path,
) -> None:
    """The accepted scenario: two new instructors, one external group, one co-taught class."""
    captured: dict[str, Any] = {}

    def handler(idx: int, req: dict[str, Any]):
        if idx == 1:
            return _sdk_interaction(
                interaction_id="int_1",
                status="requires_action",
                steps=[
                    {"type": "thought", "signature": "sig_plan"},
                    _overview_call("call_ov"),
                ],
            )
        if idx == 2:
            # Step 2-4: the model inspected the catalog and found neither instructor
            # nor the external group, so it declares them as drafts.
            overview = json.loads(req["input"][0]["result"])
            captured["overview"] = overview
            existing_names = {p["name"] for p in overview["people"]}
            assert "Miss Zainab" not in existing_names
            assert "Miss Mahnoor" not in existing_names
            assert "Amal Academy Cohort" not in {g["name"] for g in overview["groups"]}
            return _sdk_interaction(
                interaction_id="int_2",
                status="requires_action",
                steps=[
                    {
                        "type": "function_call",
                        "id": "call_add",
                        "name": "propose_add",
                        "arguments": _amal_add_arguments(),
                    }
                ],
            )
        if idx == 3:
            captured["tool_result"] = json.loads(req["input"][0]["result"])
            return _sdk_interaction(
                interaction_id="int_3",
                status="completed",
                steps=[
                    {
                        "type": "model_output",
                        "content": [
                            {
                                "type": "text",
                                "text": (
                                    "Scheduled Amal Academy Career Prep with Miss Zainab and "
                                    "Miss Mahnoor for the 45-student Amal Academy Cohort, and "
                                    "committed it as one revision."
                                ),
                            }
                        ],
                    }
                ],
            )
        raise AssertionError("Unexpected extra model round.")

    repo, service, runtime, session = _setup(tmp_path, handler)
    before = repo.get_active_schedule()
    assert before.revision_number == 1
    assert (len(before.people), len(before.groups), len(before.activities)) == (5, 3, 10)

    result = runtime.run_turn(USER_REQUEST, session)

    # --- Step 14: exactly one complete revision was committed -----------------
    tool_result = captured["tool_result"]
    assert tool_result["ok"] is True
    assert tool_result["validation_passed"] is True
    assert tool_result["committed"] is True
    assert tool_result["committed_revision"] == 2
    assert tool_result["requires_human_approval"] is False
    assert result.committed_revisions == [2]
    assert result.status == "completed"

    after = repo.get_active_schedule()
    assert after.revision_number == 2

    # --- Steps 3, 4, 7: Python created the records and their persistent IDs ---
    assert len(after.people) == 7
    assert len(after.groups) == 4
    assert len(after.activities) == 11

    zainab = next(p for p in after.people if p.name == "Miss Zainab")
    mahnoor = next(p for p in after.people if p.name == "Miss Mahnoor")
    cohort = next(g for g in after.groups if g.name == "Amal Academy Cohort")
    assert zainab.id.startswith("inst_") and zainab.id not in {"zainab", "Miss Zainab"}
    assert mahnoor.id.startswith("inst_")
    assert cohort.id.startswith("grp_")
    assert cohort.size == 45

    # --- Step 8: one candidate state carried all of it ------------------------
    activity = next(a for a in after.activities if a.title == ACTIVITY_TITLE)
    assert activity.person_id == zainab.id
    assert activity.co_person_ids == [mahnoor.id]
    assert activity.group_id == cohort.id
    assert activity_instructor_ids(activity) == [zainab.id, mahnoor.id]

    # --- Steps 9, 10: OR-Tools placed it where BOTH instructors are free ------
    assert tool_result["solver_status"] in ("OPTIMAL", "FEASIBLE")
    placement = next(a for a in after.assignments if a.activity_id == activity.id)
    occupied = set(range(placement.start_slot, placement.end_slot))
    for instructor in (zainab, mahnoor):
        free = {
            slot
            for window in instructor.availability
            if window.day == placement.day
            for slot in range(window.start_slot, window.end_slot)
        }
        assert occupied <= free, f"{instructor.name} is not free for the whole session"

    # No instructor is double-booked anywhere in the committed schedule.
    for other in after.assignments:
        if other.activity_id == activity.id or other.day != placement.day:
            continue
        other_activity = next(a for a in after.activities if a.id == other.activity_id)
        if set(activity_instructor_ids(other_activity)) & {zainab.id, mahnoor.id}:
            assert other.end_slot <= placement.start_slot or other.start_slot >= placement.end_slot

    # --- Step 11: the room genuinely fits 45 students -------------------------
    room = next(r for r in after.resources if r.id == placement.resource_id)
    assert room.capacity >= cohort.size

    # --- Step 12: the Friday Jummah break is respected ------------------------
    if placement.day == JUMMA_BREAK_DAY:
        assert not (occupied & JUMMA_BREAK_SLOTS)

    # --- Step 13: the committed state passes independent validation -----------
    revalidation = validate_schedule(after, after, OperationType.ADD, catalog_additions=None)
    assert not any("overlap" in err.lower() for err in revalidation.errors), revalidation.errors
    assert not any("unavailable" in err.lower() for err in revalidation.errors), revalidation.errors
    assert not any("Jummah" in err for err in revalidation.errors), revalidation.errors

    # --- Step 15: every unrelated existing activity is untouched --------------
    before_placements = {a.activity_id: a.placement_signature() for a in before.assignments}
    after_placements = {a.activity_id: a.placement_signature() for a in after.assignments}
    for activity_id, signature in before_placements.items():
        assert after_placements[activity_id] == signature
    assert {a.id for a in before.activities} <= {a.id for a in after.activities}
    assert {p.id for p in before.people} <= {p.id for p in after.people}

    # --- Step 16: the trace describes what actually happened ------------------
    trace = result.trace
    assert trace.tool_names == ["get_schedule_overview", "propose_add"]
    assert trace.mutation_count == 1
    assert trace.auto_committed is True
    assert trace.committed_revisions == [2]
    assert trace.validation_outcomes == [True]
    assert trace.solver_statuses and trace.solver_statuses[-1] in ("OPTIMAL", "FEASIBLE")
    assert trace.partial_completion is False
    assert trace.errors == []
    assert trace.execution_mode == "autonomous"

    # The audit log records the commit, appended to the seed entry.
    history = repo.list_history()
    assert [entry.revision_number for entry in history] == [1, 2]
    assert history[-1].operation == OperationType.ADD
    assert history[-1].actor == "autonomous_agent"


# --------------------------------------------------------------------------- #
# Failure scenario: one co-instructor unavailable
# --------------------------------------------------------------------------- #


def test_unavailable_co_instructor_fails_honestly_and_changes_nothing(
    tmp_path: Path,
) -> None:
    """Disjoint instructor availability must be explained, not worked around."""
    captured: dict[str, Any] = {}

    def handler(idx: int, req: dict[str, Any]):
        if idx == 1:
            return _sdk_interaction(
                interaction_id="int_f1",
                status="requires_action",
                steps=[_overview_call("call_ov")],
            )
        if idx == 2:
            return _sdk_interaction(
                interaction_id="int_f2",
                status="requires_action",
                steps=[
                    {
                        "type": "function_call",
                        "id": "call_add_f",
                        "name": "propose_add",
                        "arguments": _amal_add_arguments(
                            # Miss Zainab is only free on Monday morning...
                            zainab_availability=[
                                {"day": "MON", "start_slot": 0, "end_slot": 8}
                            ],
                            # ...and Miss Mahnoor only on Thursday afternoon.
                            mahnoor_availability=[
                                {"day": "THU", "start_slot": 10, "end_slot": 18}
                            ],
                        ),
                    }
                ],
            )
        if idx == 3:
            captured["tool_result"] = json.loads(req["input"][0]["result"])
            return _sdk_interaction(
                interaction_id="int_f3",
                status="completed",
                steps=[
                    {
                        "type": "model_output",
                        "content": [
                            {
                                "type": "text",
                                "text": (
                                    "I could not schedule it: Miss Zainab and Miss Mahnoor have "
                                    "no overlapping availability, so no slot works for both. "
                                    "Nothing was changed."
                                ),
                            }
                        ],
                    }
                ],
            )
        raise AssertionError("Unexpected extra model round.")

    repo, _, runtime, session = _setup(tmp_path, handler)
    before_state = repo.get_active_schedule().model_dump(mode="json")
    before_history = [e.model_dump(mode="json") for e in repo.list_history()]

    result = runtime.run_turn(USER_REQUEST, session)

    tool_result = captured["tool_result"]
    assert tool_result["committed"] is False
    assert tool_result["solver_status"] == "INFEASIBLE"
    assert tool_result["solver_status"] != "UNKNOWN"

    # The explanation names both instructors and says why.
    reported = json.dumps(tool_result)
    assert "Miss Zainab" in reported
    assert "Miss Mahnoor" in reported
    assert "simultaneously" in reported

    assert result.committed_revisions == []
    assert result.trace.auto_committed is False

    # Active catalog and schedule are byte-identical: no instructor, no group, no activity.
    after = repo.get_active_schedule()
    assert after.model_dump(mode="json") == before_state
    assert [e.model_dump(mode="json") for e in repo.list_history()] == before_history
    assert len(after.people) == 5
    assert len(after.groups) == 3
    assert len(after.activities) == 10


def test_second_identical_request_in_one_turn_is_not_applied_twice(
    tmp_path: Path,
) -> None:
    """A duplicated tool call is replayed from cache, never committed a second time."""
    arguments = _amal_add_arguments()

    def handler(idx: int, req: dict[str, Any]):
        if idx == 1:
            return _sdk_interaction(
                interaction_id="int_d1",
                status="requires_action",
                steps=[
                    {
                        "type": "function_call",
                        "id": "call_add_1",
                        "name": "propose_add",
                        "arguments": arguments,
                    }
                ],
            )
        if idx == 2:
            return _sdk_interaction(
                interaction_id="int_d2",
                status="requires_action",
                steps=[
                    {
                        "type": "function_call",
                        "id": "call_add_2",
                        "name": "propose_add",
                        "arguments": arguments,
                    }
                ],
            )
        if idx == 3:
            return _sdk_interaction(
                interaction_id="int_d3",
                status="completed",
                steps=[
                    {
                        "type": "model_output",
                        "content": [{"type": "text", "text": "Committed one revision."}],
                    }
                ],
            )
        raise AssertionError("Unexpected extra model round.")

    repo, _, runtime, session = _setup(tmp_path, handler)
    result = runtime.run_turn(USER_REQUEST, session)

    after = repo.get_active_schedule()
    assert after.revision_number == 2
    assert len(after.people) == 7
    assert len([a for a in after.activities if a.title == ACTIVITY_TITLE]) == 1
    assert result.trace.idempotent_replay_count >= 1
    assert result.trace.committed_revisions == [2]
