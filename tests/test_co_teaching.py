"""Milestone 1a regression gate: co-taught activities enforced by solver AND validator.

Every co-teaching constraint is tested twice on purpose: once through OR-Tools and
once through the independent deterministic validator on a hand-built candidate state
that never passed through the solver. A co-instructor that the solver silently ignored
would still be caught by the validator tests, and vice versa.
"""

from pathlib import Path

from pydantic import ValidationError
import pytest

from zeroclash.data import build_cs_department_seed
from zeroclash.domain import (
    Activity,
    AddActivityRequest,
    Assignment,
    DayOfWeek,
    EntityNotFoundError,
    EntityUnavailability,
    Group,
    InstitutionProfile,
    OperationType,
    Person,
    ProposalStatus,
    RepairScheduleRequest,
    Resource,
    ResourceType,
    ScheduleState,
    ScheduleValidationError,
    TimeWindow,
    UpdateActivityRequest,
    activity_instructor_ids,
    detect_affected_activity_ids,
)
from zeroclash.repository import LocalJsonRepository
from zeroclash.services import SchedulerService, compute_schedule_diff
from zeroclash.solver import SolverOutcomeStatus, solve_schedule
from zeroclash.solver.engine import (
    WEIGHT_ACTIVITY_DAY_PREF,
    WEIGHT_PERSON_DAY_PREF,
    WEIGHT_PERSON_WINDOW_PREF,
    _compute_valid_day_start_pairs,
)
from zeroclash.ui.view_models import build_timetable_grid, export_timetable_csv
from zeroclash.validator import validate_schedule
from zeroclash.validator.deterministic import CHECKED_CONSTRAINTS

MON_ONLY = [TimeWindow(day=DayOfWeek.MON, start_slot=0, end_slot=20)]


def _windows(day: DayOfWeek, start: int, end: int) -> list[TimeWindow]:
    return [TimeWindow(day=day, start_slot=start, end_slot=end)]


def _make_service(tmp_path: Path, *, seed=None) -> tuple[LocalJsonRepository, SchedulerService]:
    repo = LocalJsonRepository(tmp_path / "schedule_store.json")
    repo.initialize_if_empty(seed or build_cs_department_seed())
    return repo, SchedulerService(repository=repo)


def _co_taught_state(
    *,
    primary_availability: list[TimeWindow],
    co_availability: list[TimeWindow],
    duration_slots: int = 2,
    extra_activities: list[Activity] | None = None,
    extra_assignments: list[Assignment] | None = None,
) -> ScheduleState:
    """Build a minimal state with one co-taught activity and one compatible room."""
    return ScheduleState(
        revision_number=1,
        people=[
            Person(id="inst_a", name="Miss Zainab", role="regular_faculty", availability=primary_availability),
            Person(id="inst_b", name="Miss Mahnoor", role="visiting_faculty", availability=co_availability),
        ],
        groups=[Group(id="grp_x", name="Amal Academy Cohort", size=45, availability=MON_ONLY)],
        resources=[
            Resource(
                id="room_big",
                name="LH-101",
                resource_type=ResourceType.LECTURE_HALL,
                capacity=60,
                operating_hours=MON_ONLY,
            )
        ],
        activities=[
            Activity(
                id="act_co",
                title="Career Prep",
                person_id="inst_a",
                co_person_ids=["inst_b"],
                group_id="grp_x",
                duration_slots=duration_slots,
                required_resource_type=ResourceType.LECTURE_HALL,
            ),
            *(extra_activities or []),
        ],
        assignments=list(extra_assignments or []),
    )


# --------------------------------------------------------------------------- #
# 1. Shared helper semantics and no-co-teacher regression
# --------------------------------------------------------------------------- #


def test_activity_instructor_ids_returns_primary_only_without_co_instructors() -> None:
    """No-co-teacher regression: the helper must behave exactly as reading person_id did."""
    activity = Activity(
        id="a1",
        title="Algorithms",
        person_id="inst_tariq",
        group_id="grp_bscs_4a",
        duration_slots=2,
        required_resource_type=ResourceType.LECTURE_HALL,
    )
    assert activity.co_person_ids == []
    assert activity_instructor_ids(activity) == ["inst_tariq"]


def test_activity_instructor_ids_normalizes_and_orders_co_instructors() -> None:
    """Co-instructor IDs are stripped, deduplicated, and reported after the primary."""
    activity = Activity(
        id="a1",
        title="Capstone",
        person_id="inst_a",
        co_person_ids=["inst_b", "  inst_c  ", "inst_b"],
        group_id="grp_x",
        duration_slots=2,
        required_resource_type=ResourceType.LECTURE_HALL,
    )
    assert activity.co_person_ids == ["inst_b", "inst_c"]
    assert activity_instructor_ids(activity) == ["inst_a", "inst_b", "inst_c"]


def test_activity_rejects_primary_instructor_repeated_as_co_instructor() -> None:
    """The same person cannot be both primary instructor and co-instructor."""
    with pytest.raises(ValidationError):
        Activity(
            id="a1",
            title="Capstone",
            person_id="inst_a",
            co_person_ids=["inst_a"],
            group_id="grp_x",
            duration_slots=2,
            required_resource_type=ResourceType.LECTURE_HALL,
        )


def test_activity_rejects_blank_co_instructor_id() -> None:
    """Blank co-instructor identifiers are rejected rather than silently dropped."""
    with pytest.raises(ValidationError):
        Activity(
            id="a1",
            title="Capstone",
            person_id="inst_a",
            co_person_ids=["   "],
            group_id="grp_x",
            duration_slots=2,
            required_resource_type=ResourceType.LECTURE_HALL,
        )


def test_seed_catalog_has_no_co_instructors_so_existing_behavior_is_unchanged() -> None:
    """The baseline demonstration catalog stays single-instructor after the upgrade."""
    seed = build_cs_department_seed()
    for activity in seed.activities:
        assert activity.co_person_ids == []
        assert activity_instructor_ids(activity) == [activity.person_id]


# --------------------------------------------------------------------------- #
# 2. Stage-2 preference scoring: single-instructor behavior preserved, unanimity added
# --------------------------------------------------------------------------- #


def test_single_instructor_preference_scoring_is_unchanged() -> None:
    """A lone instructor's day and window preferences still earn their exact weights."""
    activity = Activity(
        id="act_p",
        title="Seminar",
        person_id="inst_a",
        group_id="grp_x",
        duration_slots=2,
        required_resource_type=ResourceType.LECTURE_HALL,
        preferred_days=[DayOfWeek.MON],
    )
    person = Person(
        id="inst_a",
        name="A",
        availability=MON_ONLY,
        preferred_days=[DayOfWeek.MON],
        preferred_windows=_windows(DayOfWeek.MON, 0, 4),
    )
    group = Group(id="grp_x", name="X", size=10, availability=MON_ONLY)
    avail = {(DayOfWeek.MON, s) for s in range(20)}

    _, pref_table = _compute_valid_day_start_pairs(
        activity=activity,
        persons=[person],
        group=group,
        person_avail=avail,
        group_avail=avail,
        profile=InstitutionProfile(),
    )
    scores = {(day_idx, start): score for day_idx, start, score in pref_table}
    # MON (index 0), slot 0: activity day pref + person day pref + person window pref.
    assert scores[(0, 0)] == (
        WEIGHT_ACTIVITY_DAY_PREF + WEIGHT_PERSON_DAY_PREF + WEIGHT_PERSON_WINDOW_PREF
    )
    # Slot 6 is outside the preferred window, so only the two day bonuses apply.
    assert scores[(0, 6)] == WEIGHT_ACTIVITY_DAY_PREF + WEIGHT_PERSON_DAY_PREF


def test_co_instructor_preferences_are_scored_by_unanimity_not_by_sum() -> None:
    """A day bonus is awarded once and only when every instructor prefers that day."""
    activity = Activity(
        id="act_p",
        title="Seminar",
        person_id="inst_a",
        co_person_ids=["inst_b"],
        group_id="grp_x",
        duration_slots=2,
        required_resource_type=ResourceType.LECTURE_HALL,
    )
    group = Group(id="grp_x", name="X", size=10, availability=MON_ONLY)
    avail = {(DayOfWeek.MON, s) for s in range(20)}
    agreeing = [
        Person(id="inst_a", name="A", availability=MON_ONLY, preferred_days=[DayOfWeek.MON]),
        Person(id="inst_b", name="B", availability=MON_ONLY, preferred_days=[DayOfWeek.MON]),
    ]
    disagreeing = [
        Person(id="inst_a", name="A", availability=MON_ONLY, preferred_days=[DayOfWeek.MON]),
        Person(id="inst_b", name="B", availability=MON_ONLY, preferred_days=[DayOfWeek.TUE]),
    ]

    _, agree_table = _compute_valid_day_start_pairs(
        activity=activity,
        persons=agreeing,
        group=group,
        person_avail=avail,
        group_avail=avail,
        profile=InstitutionProfile(),
    )
    _, disagree_table = _compute_valid_day_start_pairs(
        activity=activity,
        persons=disagreeing,
        group=group,
        person_avail=avail,
        group_avail=avail,
        profile=InstitutionProfile(),
    )
    agree_scores = {(d, s): sc for d, s, sc in agree_table}
    disagree_scores = {(d, s): sc for d, s, sc in disagree_table}

    # Awarded ONCE when unanimous -- never doubled for two instructors.
    assert agree_scores[(0, 0)] == WEIGHT_PERSON_DAY_PREF
    # Withheld entirely when the instructors disagree.
    assert disagree_scores[(0, 0)] == 0


# --------------------------------------------------------------------------- #
# 3. Solver: availability intersection, double-booking, missing references
# --------------------------------------------------------------------------- #


def test_solver_schedules_valid_co_taught_activity_and_validator_agrees() -> None:
    """A co-taught activity with overlapping availability solves and validates cleanly."""
    state = _co_taught_state(
        primary_availability=MON_ONLY,
        co_availability=MON_ONLY,
    )
    result = solve_schedule(state, operation=OperationType.ADD)

    assert result.status == SolverOutcomeStatus.OPTIMAL
    assert len(result.assignments) == 1
    placed = result.assignments[0]
    assert placed.day == DayOfWeek.MON
    assert placed.resource_id == "room_big"

    candidate = state.model_copy(deep=True, update={"assignments": result.assignments})
    baseline = state.model_copy(deep=True, update={"activities": [], "assignments": []})
    validation = validate_schedule(baseline, candidate, OperationType.ADD)
    assert validation.passed, validation.errors


def test_solver_places_co_taught_activity_only_inside_availability_intersection() -> None:
    """The activity must fit the narrower co-instructor window, not the primary's."""
    state = _co_taught_state(
        primary_availability=MON_ONLY,
        co_availability=_windows(DayOfWeek.MON, 6, 10),
    )
    result = solve_schedule(state, operation=OperationType.ADD)

    assert result.status == SolverOutcomeStatus.OPTIMAL
    placed = result.assignments[0]
    assert placed.start_slot >= 6
    assert placed.end_slot <= 10


def test_disjoint_co_instructor_availability_is_infeasible_and_names_both_instructors() -> None:
    """Non-overlapping instructor availability reports INFEASIBLE, never UNKNOWN."""
    state = _co_taught_state(
        primary_availability=MON_ONLY,
        co_availability=[TimeWindow(day=DayOfWeek.TUE, start_slot=0, end_slot=20)],
    )
    result = solve_schedule(state, operation=OperationType.ADD)

    assert result.status == SolverOutcomeStatus.INFEASIBLE
    assert result.status != SolverOutcomeStatus.UNKNOWN
    assert "Miss Zainab" in result.message
    assert "Miss Mahnoor" in result.message
    assert "simultaneously" in result.message
    assert result.assignments == []


def test_solver_refuses_slot_where_co_instructor_already_teaches() -> None:
    """A co-instructor's existing locked class blocks the slot exactly like the primary's."""
    busy_activity = Activity(
        id="act_busy",
        title="Existing Class",
        person_id="inst_b",
        group_id="grp_x",
        duration_slots=4,
        required_resource_type=ResourceType.LECTURE_HALL,
    )
    busy_assignment = Assignment(
        activity_id="act_busy",
        day=DayOfWeek.MON,
        start_slot=0,
        end_slot=4,
        resource_id="room_big",
    )
    state = _co_taught_state(
        primary_availability=MON_ONLY,
        co_availability=_windows(DayOfWeek.MON, 0, 8),
        extra_activities=[busy_activity],
        extra_assignments=[busy_assignment],
    )

    result = solve_schedule(state, operation=OperationType.ADD)
    assert result.status == SolverOutcomeStatus.OPTIMAL
    placed = {a.activity_id: a for a in result.assignments}

    # act_busy keeps its placement (ADD never moves existing activities)...
    assert placed["act_busy"].start_slot == 0
    assert placed["act_busy"].end_slot == 4
    # ...and the co-taught activity must start after inst_b is free again.
    assert placed["act_co"].start_slot >= 4


def test_solver_raises_entity_not_found_for_missing_co_instructor() -> None:
    """An unknown co-instructor is a hard reference error, not a silently dropped field."""
    state = _co_taught_state(primary_availability=MON_ONLY, co_availability=MON_ONLY)
    state.activities[0] = state.activities[0].model_copy(
        update={"co_person_ids": ["inst_ghost"]}
    )
    with pytest.raises(EntityNotFoundError):
        solve_schedule(state, operation=OperationType.ADD)


# --------------------------------------------------------------------------- #
# 4. Independent validator: equivalent checks on hand-built candidate states
# --------------------------------------------------------------------------- #


def test_validator_independently_rejects_co_instructor_overlap() -> None:
    """A candidate the solver never produced is still caught double-booking a co-instructor."""
    clashing_activity = Activity(
        id="act_other",
        title="Other Class",
        person_id="inst_b",
        group_id="grp_x",
        duration_slots=2,
        required_resource_type=ResourceType.LECTURE_HALL,
    )
    state = _co_taught_state(
        primary_availability=MON_ONLY,
        co_availability=MON_ONLY,
        extra_activities=[clashing_activity],
    )
    state.resources.append(
        Resource(
            id="room_second",
            name="LH-102",
            resource_type=ResourceType.LECTURE_HALL,
            capacity=60,
            operating_hours=MON_ONLY,
        )
    )
    # Same MON slots for both activities: different rooms, but inst_b teaches both.
    candidate = state.model_copy(
        deep=True,
        update={
            "assignments": [
                Assignment(
                    activity_id="act_co",
                    day=DayOfWeek.MON,
                    start_slot=0,
                    end_slot=2,
                    resource_id="room_big",
                ),
                Assignment(
                    activity_id="act_other",
                    day=DayOfWeek.MON,
                    start_slot=0,
                    end_slot=2,
                    resource_id="room_second",
                ),
            ]
        },
    )
    baseline = state.model_copy(deep=True, update={"activities": [], "assignments": []})

    result = validate_schedule(baseline, candidate, OperationType.ADD)
    assert not result.passed
    assert any("Instructor overlap for 'Miss Mahnoor'" in err for err in result.errors)


def test_validator_independently_rejects_unavailable_co_instructor() -> None:
    """A placement outside the co-instructor's availability fails independent validation."""
    state = _co_taught_state(
        primary_availability=MON_ONLY,
        co_availability=_windows(DayOfWeek.MON, 10, 20),
    )
    candidate = state.model_copy(
        deep=True,
        update={
            "assignments": [
                Assignment(
                    activity_id="act_co",
                    day=DayOfWeek.MON,
                    start_slot=0,
                    end_slot=2,
                    resource_id="room_big",
                )
            ]
        },
    )
    baseline = state.model_copy(deep=True, update={"activities": [], "assignments": []})

    result = validate_schedule(baseline, candidate, OperationType.ADD)
    assert not result.passed
    assert any(
        "Co-instructor" in err
        and "Miss Mahnoor" in err
        and "simultaneously available" in err
        for err in result.errors
    )


def test_validator_reports_missing_co_instructor_reference() -> None:
    """A co-instructor with no Person record is reported explicitly."""
    state = _co_taught_state(primary_availability=MON_ONLY, co_availability=MON_ONLY)
    broken_activity = state.activities[0].model_copy(update={"co_person_ids": ["inst_ghost"]})
    candidate = state.model_copy(
        deep=True,
        update={
            "activities": [broken_activity],
            "assignments": [
                Assignment(
                    activity_id="act_co",
                    day=DayOfWeek.MON,
                    start_slot=0,
                    end_slot=2,
                    resource_id="room_big",
                )
            ],
        },
    )
    baseline = state.model_copy(deep=True, update={"activities": [], "assignments": []})

    result = validate_schedule(baseline, candidate, OperationType.ADD)
    assert not result.passed
    assert any("missing co-instructor 'inst_ghost'" in err for err in result.errors)


def test_validator_rejects_self_referencing_co_instructor_bypassing_model_validation() -> None:
    """model_copy skips Pydantic validation, so the validator must catch this itself."""
    state = _co_taught_state(primary_availability=MON_ONLY, co_availability=MON_ONLY)
    tampered = state.activities[0].model_copy(update={"co_person_ids": ["inst_a"]})
    candidate = state.model_copy(
        deep=True,
        update={
            "activities": [tampered],
            "assignments": [
                Assignment(
                    activity_id="act_co",
                    day=DayOfWeek.MON,
                    start_slot=0,
                    end_slot=2,
                    resource_id="room_big",
                )
            ],
        },
    )
    baseline = state.model_copy(deep=True, update={"activities": [], "assignments": []})

    result = validate_schedule(baseline, candidate, OperationType.ADD)
    assert not result.passed
    assert any("again in co_person_ids" in err for err in result.errors)


def test_validator_rejects_duplicate_co_instructor_entries_bypassing_model_validation() -> None:
    """Duplicate co_person_ids entries are reported by the independent validator."""
    state = _co_taught_state(primary_availability=MON_ONLY, co_availability=MON_ONLY)
    tampered = state.activities[0].model_copy(update={"co_person_ids": ["inst_b", "inst_b"]})
    candidate = state.model_copy(
        deep=True,
        update={
            "activities": [tampered],
            "assignments": [
                Assignment(
                    activity_id="act_co",
                    day=DayOfWeek.MON,
                    start_slot=0,
                    end_slot=2,
                    resource_id="room_big",
                )
            ],
        },
    )
    baseline = state.model_copy(deep=True, update={"activities": [], "assignments": []})

    result = validate_schedule(baseline, candidate, OperationType.ADD)
    assert not result.passed
    assert any("duplicate co_person_ids" in err for err in result.errors)


def test_checked_constraints_declare_the_co_teaching_invariants() -> None:
    """The validator must advertise the new invariants it actually enforces."""
    assert "co_instructors_distinct_and_resolvable" in CHECKED_CONSTRAINTS
    assert "co_instructor_simultaneous_availability_respected" in CHECKED_CONSTRAINTS
    assert "no_person_overlap" in CHECKED_CONSTRAINTS
    assert len(CHECKED_CONSTRAINTS) == len(set(CHECKED_CONSTRAINTS))


# --------------------------------------------------------------------------- #
# 5. Disruption detection
# --------------------------------------------------------------------------- #


def test_disruption_detection_flags_activity_when_co_instructor_is_absent() -> None:
    """A co-instructor's absence must trigger a repair exactly like the primary's."""
    state = _co_taught_state(primary_availability=MON_ONLY, co_availability=MON_ONLY)
    state = state.model_copy(
        deep=True,
        update={
            "assignments": [
                Assignment(
                    activity_id="act_co",
                    day=DayOfWeek.MON,
                    start_slot=2,
                    end_slot=4,
                    resource_id="room_big",
                )
            ]
        },
    )
    request = RepairScheduleRequest(
        reason="Co-instructor on leave",
        unavailable_people=[
            EntityUnavailability(
                entity_id="inst_b",
                windows=_windows(DayOfWeek.MON, 2, 4),
            )
        ],
    )
    assert detect_affected_activity_ids(state, request) == {"act_co"}


def test_disruption_detection_ignores_unrelated_instructor() -> None:
    """Only genuinely assigned instructors trigger a repair."""
    state = _co_taught_state(primary_availability=MON_ONLY, co_availability=MON_ONLY)
    state = state.model_copy(
        deep=True,
        update={
            "assignments": [
                Assignment(
                    activity_id="act_co",
                    day=DayOfWeek.MON,
                    start_slot=2,
                    end_slot=4,
                    resource_id="room_big",
                )
            ]
        },
    )
    request = RepairScheduleRequest(
        reason="Unrelated absence",
        unavailable_people=[
            EntityUnavailability(entity_id="inst_other", windows=_windows(DayOfWeek.MON, 2, 4))
        ],
    )
    assert detect_affected_activity_ids(state, request) == set()


# --------------------------------------------------------------------------- #
# 6. Service layer: ADD and UPDATE carry co-instructors end to end
# --------------------------------------------------------------------------- #


def test_propose_add_with_co_instructor_passes_validation_and_commits(tmp_path: Path) -> None:
    """ADD plumbs co_person_ids through request, solver, validator, and commit."""
    repo, service = _make_service(tmp_path)

    proposal = service.propose_add(
        AddActivityRequest(
            title="Co-Taught Capstone Review",
            person_id="inst_tariq",
            co_person_ids=["inst_ayesha"],
            group_id="grp_bscs_6a",
            duration_slots=2,
            required_resource_type=ResourceType.LECTURE_HALL,
        )
    )

    assert proposal.status == ProposalStatus.PENDING
    assert proposal.validation_passed
    assert proposal.validation_errors == []
    assert proposal.moved_activity_ids == []

    new_activity = next(
        a for a in proposal.proposed_state.activities if a.title == "Co-Taught Capstone Review"
    )
    assert new_activity.co_person_ids == ["inst_ayesha"]

    committed = service.approve_proposal(proposal.proposal_id, actor="pytest")
    assert committed.revision_number == 2
    committed_activity = next(a for a in committed.activities if a.id == new_activity.id)
    assert committed_activity.co_person_ids == ["inst_ayesha"]

    # Both instructors are genuinely free at the committed placement.
    placement = next(a for a in committed.assignments if a.activity_id == new_activity.id)
    for other in committed.assignments:
        if other.activity_id == placement.activity_id:
            continue
        other_act = next(a for a in committed.activities if a.id == other.activity_id)
        shares_instructor = bool(
            set(activity_instructor_ids(other_act)) & set(activity_instructor_ids(committed_activity))
        )
        if shares_instructor and other.day == placement.day:
            assert other.end_slot <= placement.start_slot or other.start_slot >= placement.end_slot


def test_propose_add_rejects_unknown_co_instructor(tmp_path: Path) -> None:
    """A co-instructor that does not exist is refused before any proposal is stored."""
    repo, service = _make_service(tmp_path)
    before = repo.get_active_schedule()

    with pytest.raises(EntityNotFoundError):
        service.propose_add(
            AddActivityRequest(
                title="Ghost Co-Taught Class",
                person_id="inst_tariq",
                co_person_ids=["inst_ghost"],
                group_id="grp_bscs_6a",
                duration_slots=2,
                required_resource_type=ResourceType.LECTURE_HALL,
            )
        )

    after = repo.get_active_schedule()
    assert after.model_dump() == before.model_dump()


def test_propose_update_can_add_then_remove_a_co_instructor(tmp_path: Path) -> None:
    """UPDATE treats co_person_ids as a real change in both directions."""
    repo, service = _make_service(tmp_path)
    target_id = repo.get_active_schedule().activities[0].id

    add_proposal = service.propose_update(
        UpdateActivityRequest(activity_id=target_id, co_person_ids=["inst_ayesha"])
    )
    assert add_proposal.status == ProposalStatus.PENDING, add_proposal.validation_errors
    updated = next(a for a in add_proposal.proposed_state.activities if a.id == target_id)
    assert updated.co_person_ids == ["inst_ayesha"]
    service.approve_proposal(add_proposal.proposal_id, actor="pytest")

    remove_proposal = service.propose_update(
        UpdateActivityRequest(activity_id=target_id, co_person_ids=[])
    )
    assert remove_proposal.status == ProposalStatus.PENDING, remove_proposal.validation_errors
    cleared = next(a for a in remove_proposal.proposed_state.activities if a.id == target_id)
    assert cleared.co_person_ids == []


def test_propose_update_rejects_primary_instructor_as_co_instructor(tmp_path: Path) -> None:
    """A request making one person both primary and co-instructor is refused."""
    repo, service = _make_service(tmp_path)
    active = repo.get_active_schedule()
    target = active.activities[0]

    with pytest.raises(ScheduleValidationError):
        service.propose_update(
            UpdateActivityRequest(
                activity_id=target.id,
                co_person_ids=[target.person_id],
            )
        )


def test_update_request_rejects_contradictory_instructor_pair() -> None:
    """The request model itself rejects an explicit primary/co-instructor contradiction."""
    with pytest.raises(ValidationError):
        UpdateActivityRequest(
            activity_id="act_1",
            person_id="inst_a",
            co_person_ids=["inst_a"],
        )


def test_add_request_rejects_contradictory_instructor_pair() -> None:
    """AddActivityRequest refuses to name one person as primary and co-instructor."""
    with pytest.raises(ValidationError):
        AddActivityRequest(
            title="Bad",
            person_id="inst_a",
            co_person_ids=["inst_a"],
            group_id="grp_x",
            duration_slots=2,
            required_resource_type=ResourceType.LECTURE_HALL,
        )


# --------------------------------------------------------------------------- #
# 7. Diff, view models, and exports surface co-instructors
# --------------------------------------------------------------------------- #


def test_diff_treats_a_co_instructor_change_as_a_definition_change() -> None:
    """Adding a co-instructor is a MODIFIED definition, never a silent no-op."""
    baseline = build_cs_department_seed()
    target = baseline.activities[0]
    candidate = baseline.model_copy(deep=True)
    candidate.activities[0] = target.model_copy(update={"co_person_ids": ["inst_ayesha"]})

    report = compute_schedule_diff(baseline, candidate)
    item = next(i for i in report.items if i.activity_id == target.id)
    assert item.change_type == "MODIFIED"
    assert "co_person_ids" in item.changed_fields
    assert item.co_person_ids == ["inst_ayesha"]
    assert item.co_person_names == ["Dr. Ayesha Siddiqui"]


def test_faculty_filter_surfaces_activities_a_person_co_teaches() -> None:
    """A faculty view must include co-taught sessions, not only ones they lead."""
    state = build_cs_department_seed()
    target = state.activities[0]
    state.activities[0] = target.model_copy(update={"co_person_ids": ["inst_sana"]})

    columns = build_timetable_grid(state, view_filter="PERSON:inst_sana")
    shown = {card.activity_id for col in columns for card in col.cards if card.kind == "session"}
    assert target.id in shown

    co_card = next(
        card
        for col in columns
        for card in col.cards
        if card.activity_id == target.id
    )
    assert co_card.co_person_names == ("Ms. Sana Farooq",)


def test_csv_export_includes_co_instructor_columns() -> None:
    """CSV export discloses co-instructors for scheduled activities."""
    state = build_cs_department_seed()
    target = state.activities[0]
    state.activities[0] = target.model_copy(update={"co_person_ids": ["inst_sana"]})

    csv_text = export_timetable_csv(state)
    header = csv_text.splitlines()[0]
    assert "co_person_ids" in header
    assert "co_person_names" in header

    target_line = next(line for line in csv_text.splitlines() if target.id in line)
    assert "inst_sana" in target_line
    assert "Ms. Sana Farooq" in target_line


def test_schedule_overview_tool_reports_co_instructors(tmp_path: Path) -> None:
    """The agent's read-only overview must disclose every instructor on an activity."""
    from zeroclash.agent.tools import AgentToolExecutor

    seed = build_cs_department_seed()
    target = seed.activities[0]
    seed.activities[0] = target.model_copy(update={"co_person_ids": ["inst_sana"]})
    _, service = _make_service(tmp_path, seed=seed)

    executor = AgentToolExecutor(service)
    outcome = executor.execute_tool("get_schedule_overview", {}, call_id="call_1")

    assert outcome.payload["ok"] is True
    entry = next(
        a for a in outcome.payload["activities"] if a["activity_id"] == target.id
    )
    assert entry["co_person_ids"] == ["inst_sana"]
    assert entry["co_person_names"] == ["Ms. Sana Farooq"]
    assert entry["instructor_count"] == 2
    assert "co_teaching" in outcome.payload
