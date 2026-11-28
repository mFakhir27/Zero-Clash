"""Tests for complete autonomous timetable generation (GENERATE operation).

Every solver assertion in this module runs the real OR-Tools CP-SAT engine; no
successful solver output is faked. No test performs a live Gemini API call.
"""

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

from google.genai._gaos.types.interactions import (
    CreateModelInteraction,
    Function as InteractionFunction,
)
from google.genai._gaos.google_genai import _add_output_properties_if_interaction
from google.genai._gaos.types.interactions import Interaction
from pydantic import ValidationError
import pytest

from zeroclash.agent import (
    APPROVED_TOOL_NAMES,
    AgentSessionState,
    AgentToolExecutor,
    ZeroClashAgentRuntime,
    build_system_instruction,
    build_tool_declarations,
    validate_tool_parameter_schema,
)
from zeroclash.config import Settings
from zeroclash.data import build_cs_department_seed
from zeroclash.domain import (
    SLOTS_PER_DAY,
    Activity,
    ActivityTimeRequirement,
    AddActivityRequest,
    Assignment,
    DayOfWeek,
    EntityNotFoundError,
    EntityUnavailability,
    GenerateTimetableRequest,
    Group,
    JUMMA_BREAK_DAY,
    JUMMA_BREAK_SLOTS,
    OperationType,
    Person,
    ProposalStatus,
    RepairScheduleRequest,
    Resource,
    ResourceType,
    ScheduleState,
    ScheduleValidationError,
    StaleProposalError,
    TimeWindow,
    UpdateActivityRequest,
    compute_generation_context_fingerprint,
    expand_windows,
)
from zeroclash.repository import LocalJsonRepository
from zeroclash.services import SchedulerService
from zeroclash.solver import SolverOutcomeStatus, SolverResult, solve_schedule
from zeroclash.validator import validate_schedule


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def _make_service(
    tmp_path: Path,
    *,
    seed: ScheduleState | None = None,
) -> tuple[LocalJsonRepository, SchedulerService]:
    repo = LocalJsonRepository(tmp_path / "schedule_store.json")
    repo.initialize_if_empty(seed or build_cs_department_seed())
    return repo, SchedulerService(repository=repo, generation_timeout_seconds=30.0)


def _make_unscheduled_service(
    tmp_path: Path,
    *,
    seed: ScheduleState | None = None,
) -> tuple[LocalJsonRepository, SchedulerService]:
    """Build a repository whose catalog is intact but which has zero assignments."""
    repo, service = _make_service(tmp_path, seed=seed)
    repo.reset_to_unscheduled_catalog(actor="pytest")
    return repo, service


def _full_week_windows() -> list[TimeWindow]:
    return [
        TimeWindow(day=DayOfWeek.MON, start_slot=0, end_slot=SLOTS_PER_DAY),
        TimeWindow(day=DayOfWeek.TUE, start_slot=0, end_slot=SLOTS_PER_DAY),
        TimeWindow(day=DayOfWeek.WED, start_slot=0, end_slot=SLOTS_PER_DAY),
        TimeWindow(day=DayOfWeek.THU, start_slot=0, end_slot=SLOTS_PER_DAY),
        TimeWindow(day=DayOfWeek.FRI, start_slot=0, end_slot=10),
        TimeWindow(day=DayOfWeek.FRI, start_slot=13, end_slot=SLOTS_PER_DAY),
    ]


def _tiny_state(
    *,
    person_availability: list[TimeWindow] | None = None,
    group_size: int = 10,
    room_capacity: int = 20,
    durations: tuple[int, ...] = (2, 2),
    window: TimeWindow | None = None,
) -> ScheduleState:
    """Build a minimal single-group/single-room catalog with no assignments."""
    win = window or TimeWindow(day=DayOfWeek.MON, start_slot=0, end_slot=SLOTS_PER_DAY)
    windows = [win]
    return ScheduleState(
        revision_number=1,
        timezone="Asia/Karachi",
        people=[
            Person(
                id="p1",
                name="Dr. One",
                role="regular_faculty",
                availability=(
                    windows if person_availability is None else person_availability
                ),
            )
        ],
        groups=[Group(id="g1", name="G-1", size=group_size, availability=windows)],
        resources=[
            Resource(
                id="r1",
                name="R-1",
                resource_type=ResourceType.LECTURE_HALL,
                capacity=room_capacity,
                operating_hours=windows,
            )
        ],
        activities=[
            Activity(
                id=f"a{idx}",
                title=f"Course {idx}",
                person_id="p1",
                group_id="g1",
                duration_slots=duration,
                required_resource_type=ResourceType.LECTURE_HALL,
            )
            for idx, duration in enumerate(durations, start=1)
        ],
        assignments=[],
        updated_at=datetime(2026, 11, 26, 9, 0, tzinfo=timezone.utc),
    )


def _assert_no_conflicts(state: ScheduleState) -> None:
    """Independently verify no faculty, group, or resource double-booking exists."""
    activities = {a.id: a for a in state.activities}
    person_slots: dict[tuple[str, DayOfWeek, int], str] = {}
    group_slots: dict[tuple[str, DayOfWeek, int], str] = {}
    resource_slots: dict[tuple[str, DayOfWeek, int], str] = {}

    for assignment in state.assignments:
        activity = activities[assignment.activity_id]
        for slot in range(assignment.start_slot, assignment.end_slot):
            p_key = (activity.person_id, assignment.day, slot)
            assert p_key not in person_slots, (
                f"Faculty conflict on {p_key}: {person_slots.get(p_key)} vs {activity.id}"
            )
            person_slots[p_key] = activity.id

            g_key = (activity.group_id, assignment.day, slot)
            assert g_key not in group_slots, (
                f"Group conflict on {g_key}: {group_slots.get(g_key)} vs {activity.id}"
            )
            group_slots[g_key] = activity.id

            for res_id in assignment.all_resource_ids():
                r_key = (res_id, assignment.day, slot)
                assert r_key not in resource_slots, (
                    f"Resource conflict on {r_key}: {resource_slots.get(r_key)} vs {activity.id}"
                )
                resource_slots[r_key] = activity.id


def _make_executor(
    tmp_path: Path,
    *,
    execution_mode: str = "autonomous",
    unscheduled: bool = True,
    seed: ScheduleState | None = None,
) -> tuple[LocalJsonRepository, SchedulerService, AgentToolExecutor]:
    if unscheduled:
        repo, service = _make_unscheduled_service(tmp_path, seed=seed)
    else:
        repo, service = _make_service(tmp_path, seed=seed)
    executor = AgentToolExecutor(
        scheduler_service=service,
        execution_mode=execution_mode,  # type: ignore[arg-type]
    )
    executor.start_new_turn(execution_mode=execution_mode)  # type: ignore[arg-type]
    return repo, service, executor


# --------------------------------------------------------------------------- #
# Complete generation
# --------------------------------------------------------------------------- #


def test_repository_reset_to_unscheduled_catalog_preserves_catalog(tmp_path: Path) -> None:
    """The demo reset clears assignments only; entities and the course catalog survive."""
    repo, _ = _make_service(tmp_path)
    before = repo.get_active_schedule()
    assert before.assignments

    after = repo.reset_to_unscheduled_catalog(actor="pytest")

    assert after.assignments == []
    assert after.revision_number == 1
    assert [a.id for a in after.activities] == [a.id for a in before.activities]
    assert [p.id for p in after.people] == [p.id for p in before.people]
    assert [g.id for g in after.groups] == [g.id for g in before.groups]
    assert [r.id for r in after.resources] == [r.id for r in before.resources]
    assert repo.get_active_schedule().assignments == []
    history = repo.list_history()
    assert history[-1].operation == "RESET"


def test_generate_complete_timetable_from_unscheduled_catalog(tmp_path: Path) -> None:
    """One call schedules the ENTIRE required activity set exactly once via real OR-Tools."""
    repo, service = _make_unscheduled_service(tmp_path)
    baseline = repo.get_active_schedule()
    required_ids = sorted(a.id for a in baseline.activities)
    assert len(required_ids) == 10
    assert baseline.assignments == []

    proposal = service.generate_full_timetable(GenerateTimetableRequest())

    assert proposal.operation == OperationType.GENERATE
    assert proposal.status == ProposalStatus.PENDING
    assert proposal.solver_status in (
        SolverOutcomeStatus.OPTIMAL.value,
        SolverOutcomeStatus.FEASIBLE.value,
    )
    assert proposal.validation_passed is True
    assert proposal.validation_errors == []
    assert proposal.base_revision == baseline.revision_number
    assert proposal.validated_state_hash
    assert proposal.generation_context is not None
    assert proposal.generation_context.replace_existing is False
    assert proposal.generation_context.required_activity_ids == required_ids
    assert proposal.generation_context.scoped_activity_ids == required_ids
    assert proposal.generation_context.locked_activity_ids == []

    # Every required activity is scheduled exactly once, and nothing extra appears.
    scheduled = [a.activity_id for a in proposal.proposed_state.assignments]
    assert sorted(scheduled) == required_ids
    assert len(scheduled) == len(set(scheduled))

    # The active schedule is untouched until the proposal is committed.
    assert repo.get_active_schedule().assignments == []


def test_generated_timetable_has_no_faculty_group_or_room_conflicts(tmp_path: Path) -> None:
    """The complete generated schedule is conflict-free under an independent re-check."""
    repo, service = _make_unscheduled_service(tmp_path)
    baseline = repo.get_active_schedule()

    proposal = service.generate_full_timetable(GenerateTimetableRequest())

    _assert_no_conflicts(proposal.proposed_state)
    independent = validate_schedule(
        baseline_state=baseline,
        candidate_state=proposal.proposed_state,
        operation=OperationType.GENERATE,
        locked_activity_ids=set(),
    )
    assert independent.passed is True
    assert independent.errors == []
    assert "generation_all_required_activities_scheduled_exactly_once" in (
        independent.checked_constraints
    )


def test_generated_timetable_respects_capacity_availability_duration_and_jummah(
    tmp_path: Path,
) -> None:
    """Capacity, type, availability, duration, daily bound, and Jummah break all hold."""
    repo, service = _make_unscheduled_service(tmp_path)
    state = repo.get_active_schedule()
    proposal = service.generate_full_timetable(GenerateTimetableRequest())
    candidate = proposal.proposed_state

    activities = {a.id: a for a in candidate.activities}
    groups = {g.id: g for g in candidate.groups}
    people = {p.id: p for p in candidate.people}
    resources = {r.id: r for r in candidate.resources}
    person_avail = {p.id: expand_windows(p.availability) for p in candidate.people}
    group_avail = {g.id: expand_windows(g.availability) for g in candidate.groups}
    resource_avail = {
        r.id: expand_windows(r.operating_hours) for r in candidate.resources
    }

    for assignment in candidate.assignments:
        activity = activities[assignment.activity_id]
        group = groups[activity.group_id]
        room = resources[assignment.resource_id]

        assert assignment.end_slot - assignment.start_slot == activity.duration_slots
        assert assignment.start_slot + activity.duration_slots <= SLOTS_PER_DAY
        assert room.resource_type == activity.required_resource_type
        assert room.capacity >= group.size
        assert len(assignment.additional_resource_ids) == len(
            activity.additional_resource_types
        )
        for idx, add_id in enumerate(assignment.additional_resource_ids):
            assert resources[add_id].resource_type == activity.additional_resource_types[idx]

        for slot in range(assignment.start_slot, assignment.end_slot):
            assert not (
                assignment.day == JUMMA_BREAK_DAY and slot in JUMMA_BREAK_SLOTS
            ), f"{activity.id} overlaps the Friday Jummah break"
            assert (assignment.day, slot) in person_avail[activity.person_id]
            assert (assignment.day, slot) in group_avail[group.id]
            assert (assignment.day, slot) in resource_avail[room.id]
            for add_id in assignment.additional_resource_ids:
                assert (assignment.day, slot) in resource_avail[add_id]

    assert state.timezone == "Asia/Karachi"


def test_generation_respects_mandatory_day_and_start_slot_requirements(
    tmp_path: Path,
) -> None:
    """Explicit required_days/required_start_slots are honored as hard constraints."""
    _, service = _make_unscheduled_service(tmp_path)

    proposal = service.generate_full_timetable(
        GenerateTimetableRequest(
            activity_requirements=[
                ActivityTimeRequirement(
                    activity_id="act_bscs6a_fyp",
                    required_days=[DayOfWeek.THU],
                    required_start_slots=[14],
                ),
                ActivityTimeRequirement(
                    activity_id="act_bscs2a_pf",
                    required_days=[DayOfWeek.WED],
                ),
            ]
        )
    )

    assert proposal.status == ProposalStatus.PENDING
    assert proposal.validation_passed is True
    placements = {a.activity_id: a for a in proposal.proposed_state.assignments}
    assert placements["act_bscs6a_fyp"].day == DayOfWeek.THU
    assert placements["act_bscs6a_fyp"].start_slot == 14
    assert placements["act_bscs2a_pf"].day == DayOfWeek.WED
    assert len(proposal.proposed_state.assignments) == 10


def test_generation_rejects_unsatisfiable_mandatory_requirement(tmp_path: Path) -> None:
    """A mandatory day the assigned faculty cannot work is reported, never silently dropped."""
    repo, service = _make_unscheduled_service(tmp_path)

    # inst_sana (FYP seminar) is only available on TUE and THU.
    proposal = service.generate_full_timetable(
        GenerateTimetableRequest(
            activity_requirements=[
                ActivityTimeRequirement(
                    activity_id="act_bscs6a_fyp",
                    required_days=[DayOfWeek.WED],
                )
            ]
        )
    )

    assert proposal.status == ProposalStatus.REJECTED
    assert proposal.validation_passed is False
    assert proposal.solver_status == SolverOutcomeStatus.INFEASIBLE.value
    assert "act_bscs6a_fyp" in " ".join(proposal.validation_errors)
    assert repo.get_active_schedule().assignments == []
    assert repo.get_active_schedule().revision_number == 1


def test_generation_keeps_soft_preferences_soft(tmp_path: Path) -> None:
    """Unsatisfiable soft preferences never block a complete generation."""
    seed = build_cs_department_seed()
    # Force every BSCS-2A course onto one impossible shared day/slot preference.
    for activity in seed.activities:
        if activity.group_id == "grp_bscs_2a":
            activity.preferred_days = [DayOfWeek.MON]
            activity.preferred_start_slots = [2]
            activity.preferred_resource_ids = ["room_lh_101"]
    repo, service = _make_unscheduled_service(tmp_path, seed=seed)

    proposal = service.generate_full_timetable(GenerateTimetableRequest())

    assert proposal.status == ProposalStatus.PENDING
    assert proposal.validation_passed is True
    assert len(proposal.proposed_state.assignments) == 10
    bscs2a = [
        a
        for a in proposal.proposed_state.assignments
        if a.activity_id.startswith("act_bscs2a_")
    ]
    # The identical preference is physically satisfiable for at most one of the three,
    # so the solver legitimately leaves the others unsatisfied instead of failing.
    at_preferred = [
        a for a in bscs2a if a.day == DayOfWeek.MON and a.start_slot == 2
    ]
    assert len(bscs2a) == 3
    assert len(at_preferred) <= 1
    assert len([a for a in bscs2a if a not in at_preferred]) >= 2
    _assert_no_conflicts(proposal.proposed_state)


def test_infeasible_generation_is_rejected_and_leaves_repository_unchanged(
    tmp_path: Path,
) -> None:
    """A genuinely over-constrained catalog yields INFEASIBLE with no partial schedule."""
    # One group + one instructor with a single 2-slot window, but two 2-slot courses.
    seed = _tiny_state(
        window=TimeWindow(day=DayOfWeek.MON, start_slot=0, end_slot=2),
        durations=(2, 2),
    )
    repo, service = _make_unscheduled_service(tmp_path, seed=seed)

    proposal = service.generate_full_timetable(GenerateTimetableRequest())

    assert proposal.status == ProposalStatus.REJECTED
    assert proposal.solver_status == SolverOutcomeStatus.INFEASIBLE.value
    assert proposal.validation_passed is False
    assert proposal.validation_errors
    assert proposal.proposed_state.assignments == []

    active = repo.get_active_schedule()
    assert active.assignments == []
    assert active.revision_number == 1
    assert len(active.activities) == 2
    # No PENDING proposal was persisted for an infeasible generation.
    with pytest.raises(EntityNotFoundError):
        repo.get_proposal(proposal.proposal_id)


def test_generation_reports_missing_faculty_availability_instead_of_inventing(
    tmp_path: Path,
) -> None:
    """Missing mandatory availability data triggers a clarification error, not fake data."""
    seed = _tiny_state(person_availability=[], durations=(2,))
    repo, service = _make_unscheduled_service(tmp_path, seed=seed)

    with pytest.raises(ScheduleValidationError) as exc:
        service.generate_full_timetable(GenerateTimetableRequest())

    message = str(exc.value)
    assert "no availability windows" in message
    assert "Dr. One" in message
    assert repo.get_active_schedule().assignments == []


def test_generation_reports_missing_room_capacity_or_type(tmp_path: Path) -> None:
    """A required activity with no physically compatible room is reported as missing data."""
    seed = _tiny_state(group_size=200, room_capacity=20, durations=(2,))
    _, service = _make_unscheduled_service(tmp_path, seed=seed)

    with pytest.raises(ScheduleValidationError) as exc:
        service.generate_full_timetable(GenerateTimetableRequest())

    assert "No room of type 'lecture_hall' with capacity >= 200" in str(exc.value)


def test_generation_reports_missing_additional_equipment(tmp_path: Path) -> None:
    """A required equipment type absent from the catalog is reported, not invented."""
    seed = _tiny_state(durations=(2,))
    seed.activities[0].additional_resource_types = [ResourceType.PROJECTOR]
    _, service = _make_unscheduled_service(tmp_path, seed=seed)

    with pytest.raises(ScheduleValidationError) as exc:
        service.generate_full_timetable(GenerateTimetableRequest())

    assert "No 'projector' resource exists" in str(exc.value)


def test_generation_rejects_empty_catalog(tmp_path: Path) -> None:
    """Generation with no configured activities asks for data instead of claiming success."""
    seed = build_cs_department_seed()
    empty = seed.model_copy(deep=True, update={"activities": [], "assignments": []})
    _, service = _make_service(tmp_path, seed=empty)

    with pytest.raises(ScheduleValidationError) as exc:
        service.generate_full_timetable(GenerateTimetableRequest())

    assert "no activities" in str(exc.value)


def test_generation_does_not_overwrite_existing_timetable_without_authorization(
    tmp_path: Path,
) -> None:
    """An existing valid timetable is protected unless replace_existing=True."""
    repo, service = _make_service(tmp_path)
    before = repo.get_active_schedule()
    assert len(before.assignments) == 10

    with pytest.raises(ScheduleValidationError) as exc:
        service.generate_full_timetable(GenerateTimetableRequest())

    message = str(exc.value)
    assert "already have a committed timetable placement" in message
    assert "replace_existing=True" in message
    after = repo.get_active_schedule()
    assert after.revision_number == before.revision_number
    assert [a.model_dump() for a in after.assignments] == [
        a.model_dump() for a in before.assignments
    ]


def test_explicit_regeneration_of_existing_timetable_is_allowed(tmp_path: Path) -> None:
    """replace_existing=True authorizes a full regeneration over a committed schedule."""
    repo, service = _make_service(tmp_path)
    before = repo.get_active_schedule()

    proposal = service.generate_full_timetable(
        GenerateTimetableRequest(replace_existing=True, reason="Semester rebuild")
    )

    assert proposal.status == ProposalStatus.PENDING
    assert proposal.validation_passed is True
    assert proposal.generation_context is not None
    assert proposal.generation_context.replace_existing is True
    assert proposal.generation_context.reason == "Semester rebuild"
    assert len(proposal.proposed_state.assignments) == 10
    _assert_no_conflicts(proposal.proposed_state)
    # Still uncommitted until approval.
    assert repo.get_active_schedule().revision_number == before.revision_number


def test_scoped_regeneration_preserves_out_of_scope_activities(tmp_path: Path) -> None:
    """Generating for specific sections pins every activity of the other sections."""
    repo, service = _make_service(tmp_path)
    before = repo.get_active_schedule()
    baseline_map = {a.activity_id: a for a in before.assignments}

    proposal = service.generate_full_timetable(
        GenerateTimetableRequest(
            group_ids=["grp_bscs_6a"],
            replace_existing=True,
        )
    )

    assert proposal.status == ProposalStatus.PENDING
    assert proposal.validation_passed is True
    ctx = proposal.generation_context
    assert ctx is not None
    assert ctx.group_ids == ["grp_bscs_6a"]
    assert set(ctx.scoped_activity_ids) == {
        "act_bscs6a_ai",
        "act_bscs6a_cn_lab",
        "act_bscs6a_fyp",
    }
    assert len(ctx.locked_activity_ids) == 7

    new_map = {a.activity_id: a for a in proposal.proposed_state.assignments}
    for locked_id in ctx.locked_activity_ids:
        assert (
            new_map[locked_id].placement_signature()
            == baseline_map[locked_id].placement_signature()
        )
    assert all(aid not in ctx.scoped_activity_ids for aid in ctx.locked_activity_ids)
    assert len(new_map) == 10


def test_scoped_generation_refuses_to_silently_omit_unscheduled_activities(
    tmp_path: Path,
) -> None:
    """A narrow scope that would leave required activities unscheduled is refused."""
    repo, service = _make_unscheduled_service(tmp_path)

    with pytest.raises(ScheduleValidationError) as exc:
        service.generate_full_timetable(
            GenerateTimetableRequest(group_ids=["grp_bscs_6a"])
        )

    message = str(exc.value)
    assert "still unscheduled but fall outside the requested generation scope" in message
    assert "act_bscs2a_pf" in message
    assert repo.get_active_schedule().assignments == []


def test_generation_rejects_unknown_group_activity_and_out_of_scope_requirement(
    tmp_path: Path,
) -> None:
    """Unknown or out-of-scope references are rejected rather than guessed."""
    _, service = _make_unscheduled_service(tmp_path)

    with pytest.raises(EntityNotFoundError):
        service.generate_full_timetable(
            GenerateTimetableRequest(group_ids=["grp_does_not_exist"])
        )

    with pytest.raises(EntityNotFoundError):
        service.generate_full_timetable(
            GenerateTimetableRequest(
                activity_requirements=[
                    ActivityTimeRequirement(
                        activity_id="act_nope", required_days=[DayOfWeek.MON]
                    )
                ]
            )
        )


def test_generation_rejects_requirement_outside_requested_scope(tmp_path: Path) -> None:
    """A hard requirement for an out-of-scope activity is refused with guidance."""
    _, service = _make_service(tmp_path)

    with pytest.raises(ScheduleValidationError) as exc:
        service.generate_full_timetable(
            GenerateTimetableRequest(
                group_ids=["grp_bscs_6a"],
                replace_existing=True,
                activity_requirements=[
                    ActivityTimeRequirement(
                        activity_id="act_bscs2a_pf", required_days=[DayOfWeek.MON]
                    )
                ],
            )
        )

    assert "outside the requested generation scope" in str(exc.value)


def test_generate_request_model_validation() -> None:
    """GenerateTimetableRequest rejects malformed and meaningless input."""
    with pytest.raises(ValidationError):
        GenerateTimetableRequest(unknown_field=True)  # type: ignore[call-arg]
    with pytest.raises(ValidationError):
        GenerateTimetableRequest(reason="   ")
    with pytest.raises(ValidationError):
        GenerateTimetableRequest(group_ids=["  "])
    with pytest.raises(ValidationError):
        # A requirement entry that constrains nothing is meaningless.
        ActivityTimeRequirement(activity_id="a1")
    with pytest.raises(ValidationError):
        ActivityTimeRequirement(activity_id="a1", required_start_slots=[99])
    with pytest.raises(ValidationError):
        GenerateTimetableRequest(
            activity_requirements=[
                ActivityTimeRequirement(activity_id="a1", required_days=[DayOfWeek.MON]),
                ActivityTimeRequirement(activity_id="a1", required_start_slots=[2]),
            ]
        )

    request = GenerateTimetableRequest(group_ids=["g1", "g1", "g2"])
    assert request.group_ids == ["g1", "g2"]
    assert request.replace_existing is False
    assert request.reason == "Complete timetable generation"


# --------------------------------------------------------------------------- #
# Solver-level complete generation
# --------------------------------------------------------------------------- #


def test_solver_generate_operation_locks_out_of_scope_activities() -> None:
    """The GENERATE solver policy pins locked activities and frees the rest."""
    state = build_cs_department_seed()
    baseline_map = {a.activity_id: a for a in state.assignments}
    locked = {"act_bscs2a_pf", "act_bscs2a_dld"}

    result = solve_schedule(
        state.model_copy(deep=True),
        operation=OperationType.GENERATE,
        locked_activity_ids=locked,
        baseline_assignments=baseline_map,
        timeout_seconds=20.0,
    )

    assert result.status in (SolverOutcomeStatus.OPTIMAL, SolverOutcomeStatus.FEASIBLE)
    placements = {a.activity_id: a for a in result.assignments}
    assert len(placements) == len(state.activities)
    for locked_id in locked:
        assert (
            placements[locked_id].placement_signature()
            == baseline_map[locked_id].placement_signature()
        )


def test_solver_generate_rejects_unknown_locked_activity() -> None:
    """A locked activity ID that does not exist is a hard error, not a silent skip."""
    state = build_cs_department_seed()
    with pytest.raises(EntityNotFoundError):
        solve_schedule(
            state,
            operation=OperationType.GENERATE,
            locked_activity_ids={"act_missing"},
            baseline_assignments={a.activity_id: a for a in state.assignments},
            timeout_seconds=5.0,
        )


def test_solver_per_activity_hard_requirements_applied_to_many_activities() -> None:
    """required_*_by_activity constrains several activities at once."""
    state = build_cs_department_seed()
    state.assignments = []

    result = solve_schedule(
        state,
        operation=OperationType.GENERATE,
        locked_activity_ids=set(),
        baseline_assignments={},
        timeout_seconds=20.0,
        required_days_by_activity={
            "act_bscs2a_pf": {DayOfWeek.TUE},
            "act_bscs2a_calc": {DayOfWeek.THU},
        },
        required_start_slots_by_activity={"act_bscs2a_pf": {6}},
    )

    assert result.status in (SolverOutcomeStatus.OPTIMAL, SolverOutcomeStatus.FEASIBLE)
    placements = {a.activity_id: a for a in result.assignments}
    assert placements["act_bscs2a_pf"].day == DayOfWeek.TUE
    assert placements["act_bscs2a_pf"].start_slot == 6
    assert placements["act_bscs2a_calc"].day == DayOfWeek.THU


# --------------------------------------------------------------------------- #
# Independent validation of generated schedules
# --------------------------------------------------------------------------- #


def test_validator_rejects_generation_leaving_an_activity_unscheduled() -> None:
    """A candidate missing one required assignment fails GENERATE validation."""
    baseline = build_cs_department_seed()
    baseline.assignments = []
    candidate = build_cs_department_seed()
    candidate.assignments = [
        a for a in candidate.assignments if a.activity_id != "act_bscs4a_os"
    ]

    result = validate_schedule(
        baseline_state=baseline,
        candidate_state=candidate,
        operation=OperationType.GENERATE,
        locked_activity_ids=set(),
    )

    assert result.passed is False
    joined = " ".join(result.errors)
    assert "act_bscs4a_os" in joined
    assert "exactly once" in joined or "does not have an assignment" in joined


def test_validator_rejects_generation_that_moves_out_of_scope_activity() -> None:
    """Moving a locked out-of-scope activity fails GENERATE validation."""
    baseline = build_cs_department_seed()
    candidate = baseline.model_copy(deep=True)
    candidate.assignments = [
        a.model_copy(update={"day": DayOfWeek.THU})
        if a.activity_id == "act_bscs2a_pf"
        else a
        for a in candidate.assignments
    ]

    result = validate_schedule(
        baseline_state=baseline,
        candidate_state=candidate,
        operation=OperationType.GENERATE,
        locked_activity_ids={"act_bscs2a_pf"},
    )

    assert result.passed is False
    assert any("out-of-scope activity 'act_bscs2a_pf'" in err for err in result.errors)


def test_validator_rejects_generation_that_changes_the_catalog() -> None:
    """GENERATE may not add, remove, or redefine catalog activities."""
    baseline = build_cs_department_seed()

    removed = baseline.model_copy(deep=True)
    removed.activities = [a for a in removed.activities if a.id != "act_bscs4a_os"]
    removed.assignments = [
        a for a in removed.assignments if a.activity_id != "act_bscs4a_os"
    ]
    result_removed = validate_schedule(
        baseline_state=baseline,
        candidate_state=removed,
        operation=OperationType.GENERATE,
    )
    assert result_removed.passed is False
    assert any("removed required activities" in err for err in result_removed.errors)

    redefined = baseline.model_copy(deep=True)
    redefined.activities[0] = redefined.activities[0].model_copy(
        update={"title": "Renamed Course"}
    )
    result_redefined = validate_schedule(
        baseline_state=baseline,
        candidate_state=redefined,
        operation=OperationType.GENERATE,
    )
    assert result_redefined.passed is False
    assert any("altered the definition" in err for err in result_redefined.errors)


def test_validator_rejects_generation_violating_mandatory_day() -> None:
    """A placement contradicting an explicit mandatory day is caught independently."""
    baseline = build_cs_department_seed()
    candidate = baseline.model_copy(deep=True)

    result = validate_schedule(
        baseline_state=baseline,
        candidate_state=candidate,
        operation=OperationType.GENERATE,
        required_days_by_activity={"act_bscs2a_pf": {DayOfWeek.FRI}},
    )

    assert result.passed is False
    assert any(
        "explicit hard requirement to be scheduled on" in err for err in result.errors
    )


def test_validator_rejects_generation_with_conflicting_assignments() -> None:
    """A hand-crafted clashing candidate state never passes GENERATE validation."""
    baseline = build_cs_department_seed()
    baseline.assignments = []
    candidate = build_cs_department_seed()
    # Force a room + group clash with an existing MON 09:00 BSCS-2A lecture.
    candidate.assignments = [
        a.model_copy(update={"day": DayOfWeek.MON, "start_slot": 2, "end_slot": 5})
        if a.activity_id == "act_bscs2a_dld"
        else a
        for a in candidate.assignments
    ]

    result = validate_schedule(
        baseline_state=baseline,
        candidate_state=candidate,
        operation=OperationType.GENERATE,
    )

    assert result.passed is False
    joined = " ".join(result.errors)
    assert "overlap" in joined.lower()


# --------------------------------------------------------------------------- #
# Commit safety
# --------------------------------------------------------------------------- #


def test_autonomous_generation_commits_exactly_one_validated_revision(
    tmp_path: Path,
) -> None:
    """Autonomous mode commits one complete revision, not many partial ones."""
    repo, _, executor = _make_executor(tmp_path, execution_mode="autonomous")

    outcome = executor.execute_tool(
        "generate_full_timetable", {}, call_id="call_gen_1"
    )

    assert outcome.payload["ok"] is True
    assert outcome.payload["committed"] is True
    assert outcome.payload["validation_passed"] is True
    assert outcome.payload["proposal_status"] == ProposalStatus.APPROVED.value
    assert outcome.payload["committed_revision"] == 2
    assert outcome.payload["generated_activity_count"] == 10
    assert outcome.payload["required_activity_count"] == 10
    assert outcome.payload["requires_human_approval"] is False

    active = repo.get_active_schedule()
    assert active.revision_number == 2
    assert len(active.assignments) == 10
    _assert_no_conflicts(active)

    history = repo.list_history()
    generate_entries = [h for h in history if h.operation == OperationType.GENERATE]
    assert len(generate_entries) == 1
    assert generate_entries[0].revision_number == 2
    assert generate_entries[0].actor == "autonomous_agent"


def test_approval_mode_generation_creates_validated_pending_proposal(
    tmp_path: Path,
) -> None:
    """Approval mode leaves a validated PENDING proposal and commits nothing."""
    repo, service, executor = _make_executor(tmp_path, execution_mode="approval")

    outcome = executor.execute_tool(
        "generate_full_timetable", {}, call_id="call_gen_appr"
    )

    assert outcome.payload["ok"] is True
    assert outcome.payload["committed"] is False
    assert outcome.payload["requires_human_approval"] is True
    assert outcome.payload["proposal_status"] == ProposalStatus.PENDING.value
    proposal_id = outcome.payload["proposal_id"]

    assert repo.get_active_schedule().revision_number == 1
    assert repo.get_active_schedule().assignments == []

    stored = repo.get_proposal(proposal_id)
    assert stored.status == ProposalStatus.PENDING
    assert stored.validation_passed is True

    committed = service.approve_proposal(proposal_id, actor="human")
    assert committed.revision_number == 2
    assert len(committed.assignments) == 10


def test_rejected_generation_proposal_leaves_schedule_unchanged(tmp_path: Path) -> None:
    """Rejecting a complete-generation proposal never touches the active schedule."""
    repo, service = _make_unscheduled_service(tmp_path)
    proposal = service.generate_full_timetable(GenerateTimetableRequest())

    rejected = service.reject_proposal(proposal.proposal_id)

    assert rejected.status == ProposalStatus.REJECTED
    active = repo.get_active_schedule()
    assert active.revision_number == 1
    assert active.assignments == []
    with pytest.raises(ScheduleValidationError):
        service.approve_proposal(proposal.proposal_id)


def test_stale_generation_proposal_cannot_overwrite_newer_revision(
    tmp_path: Path,
) -> None:
    """A generation proposal built on an older revision is rejected as stale."""
    repo, service = _make_unscheduled_service(tmp_path)

    first = service.generate_full_timetable(GenerateTimetableRequest())
    second = service.generate_full_timetable(
        GenerateTimetableRequest(reason="Second concurrent generation")
    )
    assert first.base_revision == second.base_revision == 1

    committed = service.approve_proposal(first.proposal_id, actor="human")
    assert committed.revision_number == 2

    with pytest.raises(StaleProposalError):
        service.approve_proposal(second.proposal_id, actor="human")

    assert repo.get_proposal(second.proposal_id).status == ProposalStatus.STALE
    active = repo.get_active_schedule()
    assert active.revision_number == 2
    assert len(active.assignments) == 10


def test_duplicate_generation_calls_do_not_create_duplicate_commits(
    tmp_path: Path,
) -> None:
    """Replayed identical generation calls are idempotent: one commit, one revision."""
    repo, _, executor = _make_executor(tmp_path, execution_mode="autonomous")

    first = executor.execute_tool("generate_full_timetable", {}, call_id="call_a")
    replay_same_call = executor.execute_tool(
        "generate_full_timetable", {}, call_id="call_a"
    )
    replay_new_call = executor.execute_tool(
        "generate_full_timetable", {}, call_id="call_b"
    )

    assert first.payload["committed"] is True
    assert replay_same_call.payload["idempotent_replay"] is True
    assert replay_new_call.payload["idempotent_replay"] is True
    assert replay_new_call.payload["proposal_id"] == first.payload["proposal_id"]

    assert repo.get_active_schedule().revision_number == 2
    assert executor.mutation_count_in_turn == 1
    assert len([h for h in repo.list_history() if h.operation == OperationType.GENERATE]) == 1


def test_failed_generation_never_changes_the_active_schedule(tmp_path: Path) -> None:
    """A solver that cannot find a schedule leaves the repository completely untouched."""
    repo, service = _make_unscheduled_service(tmp_path)

    def _unknown_solver(*_args: Any, **_kwargs: Any) -> SolverResult:
        return SolverResult(
            status=SolverOutcomeStatus.UNKNOWN,
            assignments=[],
            message="Timed out before proving feasibility.",
        )

    service.solver_fn = _unknown_solver
    proposal = service.generate_full_timetable(GenerateTimetableRequest())

    assert proposal.status == ProposalStatus.REJECTED
    assert proposal.solver_status == SolverOutcomeStatus.UNKNOWN.value
    assert proposal.validation_passed is False
    active = repo.get_active_schedule()
    assert active.revision_number == 1
    assert active.assignments == []


def test_generation_rejects_solver_output_that_omits_activities(tmp_path: Path) -> None:
    """A FEASIBLE solver status alone is not enough: omitted activities are caught."""
    repo, service = _make_unscheduled_service(tmp_path)
    good = solve_schedule(
        repo.get_active_schedule(),
        operation=OperationType.GENERATE,
        locked_activity_ids=set(),
        baseline_assignments={},
        timeout_seconds=20.0,
    )
    partial = [a for a in good.assignments if a.activity_id != "act_bscs4a_os"]

    def _partial_solver(*_args: Any, **_kwargs: Any) -> SolverResult:
        return SolverResult(
            status=SolverOutcomeStatus.OPTIMAL,
            assignments=partial,
            message="Proven optimal schedule found.",
        )

    service.solver_fn = _partial_solver
    proposal = service.generate_full_timetable(GenerateTimetableRequest())

    assert proposal.status == ProposalStatus.REJECTED
    assert proposal.validation_passed is False
    assert any("act_bscs4a_os" in err for err in proposal.validation_errors)
    assert repo.get_active_schedule().assignments == []


def test_tampered_generation_proposal_fails_integrity_check(tmp_path: Path) -> None:
    """A stored generation proposal whose state was altered cannot be committed."""
    repo, service = _make_unscheduled_service(tmp_path)
    proposal = service.generate_full_timetable(GenerateTimetableRequest())

    tampered_state = proposal.proposed_state.model_copy(deep=True)
    tampered_state.assignments = [
        a.model_copy(update={"day": DayOfWeek.FRI, "start_slot": 10, "end_slot": 13})
        if a.activity_id == "act_bscs2a_pf"
        else a
        for a in tampered_state.assignments
    ]
    repo.save_proposal(proposal.model_copy(update={"proposed_state": tampered_state}))

    with pytest.raises(ScheduleValidationError) as exc:
        service.approve_proposal(proposal.proposal_id)

    assert "integrity check" in str(exc.value)
    assert repo.get_active_schedule().assignments == []
    assert repo.get_active_schedule().revision_number == 1


def test_generation_proposal_without_context_cannot_commit(tmp_path: Path) -> None:
    """A generation proposal stripped of its generation_context is refused at commit."""
    repo, service = _make_unscheduled_service(tmp_path)
    proposal = service.generate_full_timetable(GenerateTimetableRequest())
    repo.save_proposal(proposal.model_copy(update={"generation_context": None}))

    with pytest.raises(ScheduleValidationError) as exc:
        service.approve_proposal(proposal.proposal_id)

    assert "generation_context" in str(exc.value)
    assert repo.get_active_schedule().assignments == []


def test_generation_proposal_with_tampered_context_cannot_commit(tmp_path: Path) -> None:
    """Rewriting the stored generation scope invalidates the context fingerprint."""
    repo, service = _make_unscheduled_service(tmp_path)
    proposal = service.generate_full_timetable(GenerateTimetableRequest())
    assert proposal.generation_context is not None

    tampered_ctx = proposal.generation_context.model_copy(
        update={"replace_existing": True}
    )
    assert compute_generation_context_fingerprint(tampered_ctx) != (
        proposal.validated_context_hash
    )
    repo.save_proposal(proposal.model_copy(update={"generation_context": tampered_ctx}))

    with pytest.raises(ScheduleValidationError) as exc:
        service.approve_proposal(proposal.proposal_id)

    assert "generation-context integrity check" in str(exc.value)
    assert repo.get_active_schedule().assignments == []


def test_generation_proposal_invalidated_by_catalog_change(tmp_path: Path) -> None:
    """A pending generation proposal cannot commit after the catalog itself changes."""
    repo, service = _make_unscheduled_service(tmp_path)
    proposal = service.generate_full_timetable(GenerateTimetableRequest())

    # A new course appears in the catalog at the same revision via direct repository edit.
    active = repo.get_active_schedule()
    active.activities.append(
        Activity(
            id="act_bscs6a_new",
            title="Cloud Computing",
            person_id="inst_tariq",
            group_id="grp_bscs_6a",
            duration_slots=2,
            required_resource_type=ResourceType.LECTURE_HALL,
        )
    )
    repo._write_store_atomic(  # noqa: SLF001 - deliberate test-only store edit
        type(repo._read_store())(  # noqa: SLF001
            active_schedule=active,
            proposals={proposal.proposal_id: proposal},
            history=repo.list_history(),
        )
    )

    with pytest.raises(ScheduleValidationError) as exc:
        service.approve_proposal(proposal.proposal_id)

    assert "required activity set changed" in str(exc.value)


def test_autonomous_generation_holds_for_approval_when_out_of_scope_class_moves(
    tmp_path: Path,
) -> None:
    """Unauthorized displacement of an out-of-scope class blocks autonomous commit."""
    repo, service = _make_service(tmp_path)
    executor = AgentToolExecutor(scheduler_service=service, execution_mode="autonomous")
    executor.start_new_turn(execution_mode="autonomous")

    baseline = repo.get_active_schedule()
    good = service.generate_full_timetable(
        GenerateTimetableRequest(group_ids=["grp_bscs_6a"], replace_existing=True)
    )
    assert good.generation_context is not None

    # Simulate a solver/validator that lets an out-of-scope class drift.
    displaced_state = good.proposed_state.model_copy(deep=True)
    displaced_state.assignments = [
        a.model_copy(update={"day": DayOfWeek.THU, "start_slot": 6, "end_slot": 9})
        if a.activity_id == "act_bscs2a_pf"
        else a
        for a in displaced_state.assignments
    ]
    from zeroclash.services.diff import compute_schedule_diff

    diff = compute_schedule_diff(baseline, displaced_state)
    drifted = repo.save_proposal(
        good.model_copy(
            update={
                "proposed_state": displaced_state,
                "diffs": diff.items,
                "moved_activity_ids": diff.moved_activity_ids,
                "validated_state_hash": None,
            }
        )
    )

    def _return_drifted(_request: GenerateTimetableRequest) -> Any:
        return drifted

    service.generate_full_timetable = _return_drifted  # type: ignore[assignment]
    outcome = executor.execute_tool(
        "generate_full_timetable",
        {"group_ids": ["grp_bscs_6a"], "replace_existing": True},
        call_id="call_drift",
    )

    assert outcome.payload["committed"] is False
    assert outcome.payload["requires_human_approval"] is True
    assert "act_bscs2a_pf" in outcome.payload["displaced_unrelated_activity_ids"]
    assert repo.get_active_schedule().revision_number == baseline.revision_number


# --------------------------------------------------------------------------- #
# Existing ADD / UPDATE / REPAIR capabilities survive generation
# --------------------------------------------------------------------------- #


def test_add_update_and_repair_still_work_after_complete_generation(
    tmp_path: Path,
) -> None:
    """Continuous timetable management keeps working on a generated timetable."""
    repo, service = _make_unscheduled_service(tmp_path)
    generated = service.generate_full_timetable(GenerateTimetableRequest())
    state = service.approve_proposal(generated.proposal_id, actor="human")
    assert state.revision_number == 2

    # ADD a brand-new activity without moving the generated timetable.
    add_proposal = service.propose_add(
        AddActivityRequest(
            title="Machine Learning",
            person_id="inst_tariq",
            group_id="grp_bscs_6a",
            duration_slots=3,
            required_resource_type=ResourceType.LECTURE_HALL,
        )
    )
    assert add_proposal.status == ProposalStatus.PENDING
    assert add_proposal.operation == OperationType.ADD
    assert add_proposal.moved_existing_count == 0
    state = service.approve_proposal(add_proposal.proposal_id, actor="human")
    assert state.revision_number == 3
    assert len(state.assignments) == 11
    new_id = next(
        a.id for a in state.activities if a.title == "Machine Learning"
    )

    # UPDATE the new activity only.
    update_proposal = service.propose_update(
        UpdateActivityRequest(activity_id=new_id, duration_slots=2)
    )
    assert update_proposal.status == ProposalStatus.PENDING
    assert update_proposal.operation == OperationType.UPDATE
    assert update_proposal.moved_non_target_count == 0
    state = service.approve_proposal(update_proposal.proposal_id, actor="human")
    assert state.revision_number == 4

    # REPAIR a faculty absence on the generated timetable.
    target = next(a for a in state.assignments if a.activity_id == "act_bscs4a_os")
    repair_proposal = service.propose_repair(
        RepairScheduleRequest(
            reason="Prof. Kamran Qureshi unavailable",
            unavailable_people=[
                EntityUnavailability(
                    entity_id="inst_kamran",
                    windows=[
                        TimeWindow(
                            day=target.day,
                            start_slot=target.start_slot,
                            end_slot=target.end_slot,
                        )
                    ],
                )
            ],
        )
    )
    assert repair_proposal.operation == OperationType.REPAIR
    assert repair_proposal.status == ProposalStatus.PENDING
    assert "act_bscs4a_os" in repair_proposal.affected_activity_ids
    state = service.approve_proposal(repair_proposal.proposal_id, actor="human")
    assert state.revision_number == 5
    _assert_no_conflicts(state)
    assert len(state.assignments) == 11


def test_generation_after_incremental_changes_covers_added_activities(
    tmp_path: Path,
) -> None:
    """A regeneration includes activities that were added incrementally."""
    repo, service = _make_service(tmp_path)
    add_proposal = service.propose_add(
        AddActivityRequest(
            title="Machine Learning",
            person_id="inst_tariq",
            group_id="grp_bscs_6a",
            duration_slots=3,
            required_resource_type=ResourceType.LECTURE_HALL,
        )
    )
    service.approve_proposal(add_proposal.proposal_id, actor="human")

    proposal = service.generate_full_timetable(
        GenerateTimetableRequest(replace_existing=True)
    )

    assert proposal.status == ProposalStatus.PENDING
    assert proposal.generation_context is not None
    assert len(proposal.generation_context.required_activity_ids) == 11
    assert len(proposal.proposed_state.assignments) == 11
    _assert_no_conflicts(proposal.proposed_state)


# --------------------------------------------------------------------------- #
# Agent integration (offline, no live Gemini calls)
# --------------------------------------------------------------------------- #


def test_generate_tool_declaration_is_gemini_compatible_offline() -> None:
    """The fifth tool declaration validates against the SDK without any network call."""
    tools = build_tool_declarations()
    names = [t["name"] for t in tools]
    assert names == list(APPROVED_TOOL_NAMES)
    assert "generate_full_timetable" in names

    gen = next(t for t in tools if t["name"] == "generate_full_timetable")
    params = gen["parameters"]
    assert params["type"] == "object"
    assert set(params["properties"]) == set(GenerateTimetableRequest.model_fields)
    assert params["properties"]["replace_existing"]["type"] == "boolean"
    assert params["properties"]["group_ids"]["items"]["type"] == "string"
    req_items = params["properties"]["activity_requirements"]["items"]
    assert req_items["required"] == ["activity_id"]
    assert req_items["properties"]["required_days"]["items"]["enum"] == [
        d.value for d in DayOfWeek
    ]
    assert validate_tool_parameter_schema(params, path="generate_full_timetable") == []
    InteractionFunction.model_validate(gen)
    CreateModelInteraction.model_validate(
        {
            "model": "gemini-4-hydrogen",
            "input": "Generate a complete timetable for all BSCS sections.",
            "tools": tools,
        }
    )

    for mode in ("autonomous", "approval"):
        prompt = build_system_instruction("Asia/Karachi", execution_mode=mode)  # type: ignore[arg-type]
        assert "generate_full_timetable" in prompt
        assert "COMPLETE GENERATION" in prompt
        assert "replace_existing=True" in prompt


def test_executor_routes_each_intent_to_its_own_tool(tmp_path: Path) -> None:
    """ADD, UPDATE, REPAIR, and complete generation each keep their own handler."""
    _, _, executor = _make_executor(tmp_path, unscheduled=False)
    handlers = executor._handlers  # noqa: SLF001 - explicit allowlist inspection
    assert set(handlers) == set(APPROVED_TOOL_NAMES)
    assert handlers["propose_add"][0] is AddActivityRequest
    assert handlers["propose_update"][0] is UpdateActivityRequest
    assert handlers["propose_repair"][0] is RepairScheduleRequest
    assert handlers["generate_full_timetable"][0] is GenerateTimetableRequest
    assert (
        handlers["generate_full_timetable"][1].__name__
        == "_handle_generate_full_timetable"
    )


def test_generation_tool_rejects_unexpected_arguments(tmp_path: Path) -> None:
    """Unknown arguments on the generation tool are rejected before any solving."""
    repo, _, executor = _make_executor(tmp_path)

    outcome = executor.execute_tool(
        "generate_full_timetable",
        {"group_ids": ["grp_bscs_2a"], "force": True},
        call_id="call_bad_args",
    )

    assert outcome.payload["ok"] is False
    assert outcome.payload["error_type"] == "ValidationError"
    assert outcome.created_proposal is None
    assert repo.get_active_schedule().assignments == []


def test_generation_tool_surfaces_overwrite_protection_to_the_agent(
    tmp_path: Path,
) -> None:
    """The agent is told to ask the user instead of overwriting a live timetable."""
    repo, _, executor = _make_executor(tmp_path, unscheduled=False)
    before = repo.get_active_schedule()

    outcome = executor.execute_tool(
        "generate_full_timetable", {}, call_id="call_protected"
    )

    assert outcome.payload["ok"] is False
    assert outcome.payload["committed"] is False
    assert "replace_existing=True" in outcome.payload["error"]
    assert outcome.created_proposal is None
    assert repo.get_active_schedule().revision_number == before.revision_number


def test_generation_tool_reports_missing_input_without_inventing_data(
    tmp_path: Path,
) -> None:
    """Missing mandatory data reaches the agent as an error, never as invented values."""
    seed = _tiny_state(person_availability=[], durations=(2,))
    repo, _, executor = _make_executor(tmp_path, seed=seed)

    outcome = executor.execute_tool(
        "generate_full_timetable", {}, call_id="call_missing"
    )

    assert outcome.payload["ok"] is False
    assert outcome.payload["error_type"] == "ScheduleValidationError"
    assert "no availability windows" in outcome.payload["error"]
    assert outcome.created_proposal is None
    assert repo.get_active_schedule().assignments == []


def _sdk_interaction(
    *,
    interaction_id: str,
    status: str,
    steps: list[dict[str, Any]],
) -> Interaction:
    """Build an authentic SDK Interaction object using google-genai's own schema."""
    parsed = Interaction.model_validate(
        {"id": interaction_id, "status": status, "steps": steps}
    )
    return _add_output_properties_if_interaction(parsed)


class _ScriptedInteractions:
    """Fake client.interactions validating every request against the SDK schema."""

    def __init__(self, handler: Any) -> None:
        self._handler = handler
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Interaction:
        CreateModelInteraction.model_validate(kwargs)
        self.calls.append(kwargs)
        return self._handler(len(self.calls), kwargs)


class _FakeClient:
    """Offline fake Gemini Developer client; performs no network traffic."""

    def __init__(self, handler: Any) -> None:
        self.vertexai = False
        self.interactions = _ScriptedInteractions(handler)


def test_full_generation_intent_routes_through_the_runtime_to_one_commit(
    tmp_path: Path,
) -> None:
    """A natural-language full-generation turn reaches the generation workflow and commits once."""
    repo, service = _make_unscheduled_service(tmp_path)

    def _handler(idx: int, req: dict[str, Any]) -> Interaction:
        if idx == 1:
            assert len(req["tools"]) == len(APPROVED_TOOL_NAMES)
            assert any(t["name"] == "generate_full_timetable" for t in req["tools"])
            return _sdk_interaction(
                interaction_id="int_1",
                status="requires_action",
                steps=[
                    {
                        "type": "function_call",
                        "id": "call_ov",
                        "name": "get_schedule_overview",
                        "arguments": {},
                    }
                ],
            )
        if idx == 2:
            overview = json.loads(req["input"][0]["result"])
            assert overview["ok"] is True
            # The catalog is the source of truth: every activity is still Unassigned.
            assert len(overview["activities"]) == 10
            assert all(a["time_range"] == "Unassigned" for a in overview["activities"])
            return _sdk_interaction(
                interaction_id="int_2",
                status="requires_action",
                steps=[
                    {
                        "type": "function_call",
                        "id": "call_gen",
                        "name": "generate_full_timetable",
                        "arguments": {"group_ids": []},
                    }
                ],
            )
        if idx == 3:
            gen = json.loads(req["input"][0]["result"])
            assert gen["ok"] is True
            assert gen["committed"] is True
            assert gen["generated_activity_count"] == 10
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
                                    "Committed the complete timetable at revision "
                                    f"{gen['committed_revision']}: all 10 required "
                                    "activities scheduled."
                                ),
                            }
                        ],
                    }
                ],
            )
        raise AssertionError("Unexpected extra API call.")

    settings = Settings(
        _env_file=None,
        gemini_api_key="test-fake-key-do-not-leak",
        gemini_model="gemini-4-hydrogen",
    )
    runtime = ZeroClashAgentRuntime(
        scheduler_service=service,
        settings=settings,
        client=_FakeClient(_handler),
        execution_mode="autonomous",
        sleep_fn=lambda _d: None,
    )
    session: AgentSessionState = runtime.create_session()

    result = runtime.run_turn(
        "Generate a complete timetable for all BSCS sections using the available "
        "courses, faculty members and classrooms. Avoid scheduling conflicts.",
        session=session,
    )

    assert result.status == "completed"
    assert result.trace.tools_requested == [
        "get_schedule_overview",
        "generate_full_timetable",
    ]
    assert result.trace.auto_committed is True
    assert result.committed_revisions == [2]
    assert result.trace.mutation_count == 1
    assert result.trace.solver_statuses[0] in ("OPTIMAL", "FEASIBLE")
    assert result.trace.validation_outcomes == [True]

    active = repo.get_active_schedule()
    assert active.revision_number == 2
    assert len(active.assignments) == 10
    _assert_no_conflicts(active)


def test_runtime_reports_infeasible_generation_without_claiming_success(
    tmp_path: Path,
) -> None:
    """An infeasible generation turn is reported honestly and commits nothing."""
    seed = _tiny_state(
        window=TimeWindow(day=DayOfWeek.MON, start_slot=0, end_slot=2),
        durations=(2, 2),
    )
    repo, service = _make_unscheduled_service(tmp_path, seed=seed)

    def _handler(idx: int, req: dict[str, Any]) -> Interaction:
        if idx == 1:
            return _sdk_interaction(
                interaction_id="int_1",
                status="requires_action",
                steps=[
                    {
                        "type": "function_call",
                        "id": "call_gen",
                        "name": "generate_full_timetable",
                        "arguments": {},
                    }
                ],
            )
        if idx == 2:
            payload = json.loads(req["input"][0]["result"])
            assert payload["ok"] is False
            assert payload["committed"] is False
            assert payload["solver_status"] == "INFEASIBLE"
            assert req["input"][0]["is_error"] is True
            return _sdk_interaction(
                interaction_id="int_2",
                status="completed",
                steps=[
                    {
                        "type": "model_output",
                        "content": [
                            {
                                "type": "text",
                                "text": (
                                    "Generation is INFEASIBLE: the available Monday window "
                                    "cannot hold both courses. Nothing was committed."
                                ),
                            }
                        ],
                    }
                ],
            )
        raise AssertionError("Unexpected extra API call.")

    settings = Settings(
        _env_file=None,
        gemini_api_key="test-fake-key-do-not-leak",
        gemini_model="gemini-4-hydrogen",
    )
    runtime = ZeroClashAgentRuntime(
        scheduler_service=service,
        settings=settings,
        client=_FakeClient(_handler),
        execution_mode="autonomous",
        sleep_fn=lambda _d: None,
    )

    result = runtime.run_turn(
        "Poora timetable bana dein.", session=runtime.create_session()
    )

    assert result.status == "completed"
    assert result.committed_revisions == []
    assert result.trace.auto_committed is False
    assert result.trace.solver_statuses == ["INFEASIBLE"]
    active = repo.get_active_schedule()
    assert active.revision_number == 1
    assert active.assignments == []
