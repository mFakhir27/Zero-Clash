"""Stage A/B: institution profile and generic academic cohort metadata.

Every configurable setting in `InstitutionProfile` is enforced TWICE here: once
through the OR-Tools CP-SAT solver and once through the independent deterministic
validator, on a hand-built candidate state the solver never produced. Nothing may be
configurable unless both enforce it, so each test that proves the solver respects a
setting has a sibling that proves the validator catches a violation of it.
"""

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from zeroclash.data import build_cs_department_seed
from zeroclash.domain.models import (
    DAY_ORDER,
    DEFAULT_WORKING_DAYS,
    JUMMA_BREAK_DAY,
    JUMMA_BREAK_NAME,
    JUMMA_BREAK_SLOTS,
    SLOTS_PER_DAY,
    Activity,
    Assignment,
    BreakWindow,
    DayOfWeek,
    Group,
    InstitutionProfile,
    InstitutionType,
    OperationType,
    Person,
    Resource,
    ResourceType,
    ScheduleState,
    SubjectRequirement,
    TimeWindow,
    institution_default_operating_windows,
    jummah_break_window,
    slot_to_clock,
)
from zeroclash.repository import LocalJsonRepository
from zeroclash.repository.local_json import CURRENT_SCHEMA_VERSION, LEGACY_SCHEMA_VERSION
from zeroclash.solver.engine import solve_schedule
from zeroclash.solver.status import SolverOutcomeStatus
from zeroclash.validator.deterministic import CHECKED_CONSTRAINTS, validate_schedule


def _full_week(days: list[DayOfWeek], start: int = 0, end: int = SLOTS_PER_DAY) -> list[TimeWindow]:
    """Return wide-open availability windows across the given days."""
    return [TimeWindow(day=day, start_slot=start, end_slot=end) for day in days]


def _single_activity_state(
    profile: InstitutionProfile,
    *,
    availability_days: list[DayOfWeek],
    duration_slots: int = 2,
) -> ScheduleState:
    """Build a minimal one-activity state whose only real constraint is the profile."""
    windows = _full_week(availability_days)
    return ScheduleState(
        profile=profile,
        timezone=profile.timezone,
        people=[Person(id="p1", name="Mr. Ali Raza", availability=windows)],
        groups=[
            Group(
                id="g1",
                name="First Year ICS A",
                size=40,
                availability=windows,
                program="ICS",
                academic_level="First Year",
                section="A",
            )
        ],
        resources=[
            Resource(
                id="r1",
                name="Room 1",
                resource_type=ResourceType.LECTURE_HALL,
                capacity=50,
                operating_hours=windows,
            )
        ],
        activities=[
            Activity(
                id="a1",
                title="Mathematics",
                person_id="p1",
                group_id="g1",
                duration_slots=duration_slots,
                required_resource_type=ResourceType.LECTURE_HALL,
            )
        ],
    )


def _place(state: ScheduleState, day: DayOfWeek, start_slot: int) -> ScheduleState:
    """Return a candidate state with activity a1 forced onto an exact placement.

    `model_copy` bypasses Pydantic validation deliberately, so the independent
    validator is handed a placement the solver would never have produced.
    """
    candidate = state.model_copy(deep=True)
    duration = candidate.activities[0].duration_slots
    candidate.assignments = [
        Assignment(
            activity_id="a1",
            day=day,
            start_slot=start_slot,
            end_slot=start_slot + duration,
            resource_id="r1",
        )
    ]
    return candidate


# ---------------------------------------------------------------- default profile


def test_default_profile_reproduces_the_historical_monday_to_friday_week() -> None:
    """A record with no profile must behave exactly as ZeroClash did before this change."""
    profile = InstitutionProfile()

    assert profile.institution_type is InstitutionType.UNIVERSITY
    assert profile.timezone == "Asia/Karachi"
    assert profile.working_days == list(DEFAULT_WORKING_DAYS)
    assert DayOfWeek.SAT not in profile.working_days
    assert profile.day_start_slot == 0
    assert profile.day_end_slot == SLOTS_PER_DAY
    assert [brk.name for brk in profile.breaks] == [JUMMA_BREAK_NAME]

    jummah = profile.breaks[0]
    assert jummah.day is JUMMA_BREAK_DAY
    assert set(jummah.slot_indices()) == set(JUMMA_BREAK_SLOTS)
    assert jummah.clock_label() == "13:00-14:30"


def test_default_operating_windows_match_the_previous_hardcoded_windows() -> None:
    """The only sanctioned default availability is unchanged for the default profile."""
    assert [w.model_dump() for w in institution_default_operating_windows()] == [
        {"day": "MON", "start_slot": 0, "end_slot": 20},
        {"day": "TUE", "start_slot": 0, "end_slot": 20},
        {"day": "WED", "start_slot": 0, "end_slot": 20},
        {"day": "THU", "start_slot": 0, "end_slot": 20},
        {"day": "FRI", "start_slot": 0, "end_slot": 10},
        {"day": "FRI", "start_slot": 13, "end_slot": 20},
    ]


def test_saturday_exists_in_the_enum_but_is_not_schedulable_by_default() -> None:
    """Adding SAT to DayOfWeek must not make Saturday schedulable for anyone."""
    assert DayOfWeek.SAT in DAY_ORDER
    assert DAY_ORDER.index(DayOfWeek.SAT) == len(DAY_ORDER) - 1

    profile = InstitutionProfile()
    assert profile.is_working_day(DayOfWeek.SAT) is False
    assert profile.open_slots_for_day(DayOfWeek.SAT) == []
    assert profile.permits_placement(DayOfWeek.SAT, 0, 2) is False
    assert not any(w.day is DayOfWeek.SAT for w in profile.operating_windows())


def test_seed_department_carries_the_default_pakistani_profile() -> None:
    """The shipped CS department demo keeps Jummah and a five-day week."""
    seed = build_cs_department_seed()

    assert seed.profile.institution_type is InstitutionType.UNIVERSITY
    assert seed.profile.working_days == list(DEFAULT_WORKING_DAYS)
    assert [brk.name for brk in seed.profile.breaks] == [JUMMA_BREAK_NAME]
    assert seed.profile.timezone == seed.timezone == "Asia/Karachi"
    assert seed.subject_requirements == []


# ---------------------------------------------------------------- profile validation


def test_profile_normalizes_and_deduplicates_working_days() -> None:
    """Working days are stored deduplicated in canonical Monday-first order."""
    profile = InstitutionProfile(
        working_days=[DayOfWeek.SAT, DayOfWeek.MON, DayOfWeek.SAT, DayOfWeek.WED]
    )
    assert profile.working_days == [DayOfWeek.MON, DayOfWeek.WED, DayOfWeek.SAT]


def test_profile_rejects_an_empty_working_week() -> None:
    """An institution with no working days could never be scheduled."""
    with pytest.raises(ValidationError):
        InstitutionProfile(working_days=[])


def test_profile_rejects_an_inverted_operating_window() -> None:
    """day_start_slot must be strictly before day_end_slot."""
    with pytest.raises(ValidationError, match="day_start_slot"):
        InstitutionProfile(day_start_slot=12, day_end_slot=8)


def test_profile_rejects_a_period_longer_than_the_operating_window() -> None:
    """A default period that cannot fit in a day is a configuration error, not a default."""
    with pytest.raises(ValidationError, match="default_period_slots"):
        InstitutionProfile(day_start_slot=0, day_end_slot=2, default_period_slots=4)


def test_profile_rejects_a_working_day_fully_consumed_by_breaks() -> None:
    """A working day with no schedulable slot left is rejected rather than silently idle."""
    with pytest.raises(ValidationError, match="no schedulable slot"):
        InstitutionProfile(
            working_days=[DayOfWeek.MON],
            day_start_slot=0,
            day_end_slot=4,
            default_period_slots=1,
            breaks=[BreakWindow(name="All day", day=DayOfWeek.MON, start_slot=0, end_slot=4)],
        )


def test_break_window_rejects_an_inverted_range_and_blank_name() -> None:
    """A break must name itself and cover at least one slot."""
    with pytest.raises(ValidationError):
        BreakWindow(name="Bad", day=DayOfWeek.MON, start_slot=6, end_slot=6)
    with pytest.raises(ValidationError):
        BreakWindow(name="   ", day=DayOfWeek.MON, start_slot=0, end_slot=2)


def test_profile_rejects_an_unknown_timezone() -> None:
    """A configured timezone must be a real IANA identifier."""
    with pytest.raises(ValidationError, match="timezone"):
        InstitutionProfile(timezone="Mars/Olympus_Mons")


def test_operating_windows_split_around_every_break() -> None:
    """Break windows carve the day into maximal contiguous schedulable runs."""
    profile = InstitutionProfile(
        working_days=[DayOfWeek.MON],
        day_start_slot=0,
        day_end_slot=12,
        breaks=[
            BreakWindow(name="Assembly", day=DayOfWeek.MON, start_slot=0, end_slot=1),
            BreakWindow(name="Lunch", day=DayOfWeek.MON, start_slot=6, end_slot=8),
        ],
    )
    assert [(w.day.value, w.start_slot, w.end_slot) for w in profile.operating_windows()] == [
        ("MON", 1, 6),
        ("MON", 8, 12),
    ]


def test_slot_clock_labels_are_anchored_at_eight_in_the_morning() -> None:
    """The half-hour grid is fixed, so slot labels are unambiguous."""
    assert slot_to_clock(0) == "08:00"
    assert slot_to_clock(10) == "13:00"
    assert slot_to_clock(SLOTS_PER_DAY) == "18:00"


# ---------------------------------------------------------------- solver enforcement


def test_solver_schedules_on_saturday_for_a_six_day_college() -> None:
    """A college that works Saturday can have Saturday-only availability solved."""
    profile = InstitutionProfile(
        name="Example College",
        institution_type=InstitutionType.COLLEGE,
        working_days=[DayOfWeek.MON, DayOfWeek.SAT],
    )
    state = _single_activity_state(profile, availability_days=[DayOfWeek.SAT])

    result = solve_schedule(state, operation=OperationType.GENERATE, timeout_seconds=10.0)

    assert result.status is SolverOutcomeStatus.OPTIMAL
    assert [a.day for a in result.assignments] == [DayOfWeek.SAT]


def test_solver_refuses_saturday_when_the_institution_does_not_work_saturday() -> None:
    """A non-working day is infeasible, and the message names the configured week."""
    profile = InstitutionProfile(name="Five Day University", working_days=[DayOfWeek.MON])
    state = _single_activity_state(profile, availability_days=[DayOfWeek.SAT])

    result = solve_schedule(state, operation=OperationType.GENERATE, timeout_seconds=10.0)

    assert result.status is SolverOutcomeStatus.INFEASIBLE
    assert "MON working week" in result.message
    assert result.assignments == []


def test_solver_respects_a_narrowed_daily_operating_window() -> None:
    """A class may not start before opening or run past closing time."""
    profile = InstitutionProfile(
        working_days=[DayOfWeek.MON], day_start_slot=4, day_end_slot=8
    )
    state = _single_activity_state(profile, availability_days=[DayOfWeek.MON], duration_slots=2)

    result = solve_schedule(state, operation=OperationType.GENERATE, timeout_seconds=10.0)

    assert result.status is SolverOutcomeStatus.OPTIMAL
    placement = result.assignments[0]
    assert placement.start_slot >= 4
    assert placement.end_slot <= 8


def test_solver_refuses_a_class_that_cannot_fit_inside_the_operating_window() -> None:
    """A session longer than the open day is infeasible, never truncated."""
    profile = InstitutionProfile(
        working_days=[DayOfWeek.MON],
        day_start_slot=4,
        day_end_slot=7,
        default_period_slots=1,
    )
    state = _single_activity_state(profile, availability_days=[DayOfWeek.MON], duration_slots=5)

    result = solve_schedule(state, operation=OperationType.GENERATE, timeout_seconds=10.0)

    assert result.status is SolverOutcomeStatus.INFEASIBLE
    assert "daily operating window" in result.message


def test_solver_avoids_a_custom_break_window() -> None:
    """A break configured by the institution is as hard as the Jummah break."""
    profile = InstitutionProfile(
        working_days=[DayOfWeek.MON],
        day_start_slot=0,
        day_end_slot=6,
        breaks=[BreakWindow(name="Morning Assembly", day=DayOfWeek.MON, start_slot=0, end_slot=4)],
    )
    state = _single_activity_state(profile, availability_days=[DayOfWeek.MON], duration_slots=2)

    result = solve_schedule(state, operation=OperationType.GENERATE, timeout_seconds=10.0)

    assert result.status is SolverOutcomeStatus.OPTIMAL
    assert result.assignments[0].start_slot == 4


def test_solver_reports_the_break_when_a_break_makes_the_day_unusable() -> None:
    """When only break time is left the solve is infeasible and names the break."""
    profile = InstitutionProfile(
        working_days=[DayOfWeek.MON],
        day_start_slot=0,
        day_end_slot=6,
        default_period_slots=1,
        breaks=[BreakWindow(name="Morning Assembly", day=DayOfWeek.MON, start_slot=2, end_slot=6)],
    )
    state = _single_activity_state(profile, availability_days=[DayOfWeek.MON], duration_slots=4)

    result = solve_schedule(state, operation=OperationType.GENERATE, timeout_seconds=10.0)

    assert result.status is SolverOutcomeStatus.INFEASIBLE
    assert "Morning Assembly" in result.message


# ---------------------------------------------------------------- validator enforcement


def test_validator_independently_rejects_a_non_working_day_placement() -> None:
    """The validator catches a Saturday class with no help from the solver."""
    profile = InstitutionProfile(name="Five Day University", working_days=[DayOfWeek.MON])
    baseline = _single_activity_state(profile, availability_days=DAY_ORDER[:])
    candidate = _place(baseline, DayOfWeek.SAT, 0)

    result = validate_schedule(baseline, candidate, OperationType.GENERATE)

    assert result.passed is False
    assert any("not a working day" in err and "SAT" in err for err in result.errors)
    assert "institution_working_days_respected" in result.checked_constraints


def test_validator_independently_rejects_a_placement_outside_opening_hours() -> None:
    """A class starting before opening time fails independent validation."""
    profile = InstitutionProfile(working_days=[DayOfWeek.MON], day_start_slot=4, day_end_slot=8)
    baseline = _single_activity_state(profile, availability_days=[DayOfWeek.MON])
    candidate = _place(baseline, DayOfWeek.MON, 0)

    result = validate_schedule(baseline, candidate, OperationType.GENERATE)

    assert result.passed is False
    assert any("daily operating window" in err for err in result.errors)
    assert "institution_operating_window_respected" in result.checked_constraints


def test_validator_independently_rejects_a_custom_break_violation() -> None:
    """A configured break is enforced by the validator, not only by the solver."""
    profile = InstitutionProfile(
        working_days=[DayOfWeek.MON],
        day_start_slot=0,
        day_end_slot=8,
        breaks=[BreakWindow(name="Morning Assembly", day=DayOfWeek.MON, start_slot=0, end_slot=4)],
    )
    baseline = _single_activity_state(profile, availability_days=[DayOfWeek.MON])
    candidate = _place(baseline, DayOfWeek.MON, 2)

    result = validate_schedule(baseline, candidate, OperationType.GENERATE)

    assert result.passed is False
    assert any("Morning Assembly" in err for err in result.errors)
    assert "institution_break_windows_respected" in result.checked_constraints


def test_validator_still_rejects_a_jummah_violation_by_name() -> None:
    """The default Jummah break keeps failing validation, and the message still says so."""
    profile = InstitutionProfile()
    baseline = _single_activity_state(profile, availability_days=list(DEFAULT_WORKING_DAYS))
    candidate = _place(baseline, DayOfWeek.FRI, 10)

    result = validate_schedule(baseline, candidate, OperationType.GENERATE)

    assert result.passed is False
    assert any("Jummah" in err for err in result.errors)
    assert "friday_jummah_break_respected" in result.checked_constraints


def test_validator_rejects_a_proposal_that_edits_the_institution_profile() -> None:
    """A proposal may not delete the constraint it is about to violate."""
    profile = InstitutionProfile(working_days=[DayOfWeek.MON])
    baseline = _single_activity_state(profile, availability_days=DAY_ORDER[:])
    candidate = _place(baseline, DayOfWeek.SAT, 0)
    object.__setattr__(
        candidate,
        "profile",
        profile.model_copy(update={"working_days": [DayOfWeek.MON, DayOfWeek.SAT]}),
    )

    result = validate_schedule(baseline, candidate, OperationType.GENERATE)

    assert result.passed is False
    assert any(
        "modified the institution profile field(s)" in err and "working_days" in err
        for err in result.errors
    )
    assert "institution_profile_preserved" in result.checked_constraints


def test_validator_rejects_a_proposal_that_edits_subject_requirements() -> None:
    """Teaching requirements are academic policy; a scheduling proposal may not touch them."""
    baseline = _single_activity_state(
        InstitutionProfile(), availability_days=list(DEFAULT_WORKING_DAYS)
    )
    baseline.subject_requirements = [
        SubjectRequirement(
            id="req_1",
            subject="Mathematics",
            group_id="g1",
            instructor_ids=["p1"],
            sessions_per_week=1,
            duration_slots=2,
            required_resource_type=ResourceType.LECTURE_HALL,
        )
    ]
    candidate = _place(baseline, DayOfWeek.MON, 0)
    candidate.subject_requirements = []

    result = validate_schedule(baseline, candidate, OperationType.GENERATE)

    assert result.passed is False
    assert any("removed subject requirement(s)" in err for err in result.errors)
    assert "subject_requirements_preserved" in result.checked_constraints


def test_validator_rejects_an_unresolvable_subject_requirement_reference() -> None:
    """A requirement pointing at a non-existent instructor is an error, never a guess."""
    baseline = _single_activity_state(
        InstitutionProfile(), availability_days=list(DEFAULT_WORKING_DAYS)
    )
    requirement = SubjectRequirement(
        id="req_1",
        subject="Mathematics",
        group_id="g1",
        instructor_ids=["inst_ghost"],
        sessions_per_week=1,
        duration_slots=2,
        required_resource_type=ResourceType.LECTURE_HALL,
    )
    baseline.subject_requirements = [requirement]
    candidate = _place(baseline, DayOfWeek.MON, 0)
    candidate.subject_requirements = [requirement]

    result = validate_schedule(baseline, candidate, OperationType.GENERATE)

    assert result.passed is False
    assert any("unknown instructor(s)" in err and "inst_ghost" in err for err in result.errors)
    assert "subject_requirement_references_valid" in result.checked_constraints


def test_validator_rejects_an_activity_disagreeing_with_its_subject_requirement() -> None:
    """An activity must agree with the requirement it claims to come from."""
    baseline = _single_activity_state(
        InstitutionProfile(), availability_days=list(DEFAULT_WORKING_DAYS)
    )
    baseline.groups.append(
        Group(id="g2", name="First Year ICS B", size=40, availability=baseline.groups[0].availability)
    )
    requirement = SubjectRequirement(
        id="req_1",
        subject="Mathematics",
        group_id="g2",
        instructor_ids=["p1"],
        sessions_per_week=1,
        duration_slots=2,
        required_resource_type=ResourceType.LECTURE_HALL,
    )
    baseline.subject_requirements = [requirement]
    baseline.activities[0] = baseline.activities[0].model_copy(
        update={"subject_requirement_id": "req_1"}
    )
    candidate = _place(baseline, DayOfWeek.MON, 0)

    result = validate_schedule(baseline, candidate, OperationType.GENERATE)

    assert result.passed is False
    assert any("its subject requirement 'req_1' is for group 'g2'" in err for err in result.errors)


def test_validator_uses_the_profile_timezone_not_a_hardcoded_one() -> None:
    """A mismatch between the stored timezone and the configured one is an error."""
    profile = InstitutionProfile(working_days=[DayOfWeek.MON])
    baseline = _single_activity_state(profile, availability_days=[DayOfWeek.MON])
    candidate = _place(baseline, DayOfWeek.MON, 0)

    clean = validate_schedule(baseline, candidate, OperationType.GENERATE)
    assert clean.passed is True, clean.errors
    assert "institution_timezone_matches_profile" in clean.checked_constraints

    mismatched = candidate.model_copy(deep=True)
    object.__setattr__(mismatched, "timezone", "UTC")
    result = validate_schedule(baseline, mismatched, OperationType.GENERATE)

    assert result.passed is False
    assert any("Asia/Karachi" in err and "UTC" in err for err in result.errors)


def test_checked_constraints_declare_the_institution_invariants_once_each() -> None:
    """Every new institution invariant is declared, and the list stays duplicate-free."""
    for name in (
        "institution_working_days_respected",
        "institution_operating_window_respected",
        "institution_break_windows_respected",
        "institution_profile_preserved",
        "institution_timezone_matches_profile",
        "subject_requirements_preserved",
        "subject_requirement_references_valid",
    ):
        assert name in CHECKED_CONSTRAINTS
    assert len(CHECKED_CONSTRAINTS) == len(set(CHECKED_CONSTRAINTS))


# ---------------------------------------------------------------- academic metadata


def test_group_academic_metadata_is_optional_and_backward_compatible() -> None:
    """An old group record with no academic metadata loads with empty fields."""
    legacy = Group(id="g1", name="BSCS-2A", size=50)

    assert legacy.department == legacy.program == legacy.academic_level == legacy.section == ""
    assert legacy.academic_path() == ""


def test_group_academic_metadata_describes_a_college_section() -> None:
    """A college section is expressed with program, academic level, and section."""
    group = Group(
        id="g1",
        name="First Year ICS - A",
        size=45,
        program="ICS",
        academic_level="First Year",
        section="A",
    )
    assert group.academic_path() == "ICS / First Year / A"


def test_group_academic_metadata_describes_a_university_section() -> None:
    """A university section adds the department above the program."""
    group = Group(
        id="g2",
        name="BSCS-1A",
        size=55,
        department="Computer Science",
        program="BSCS",
        academic_level="Semester 1",
        section="A",
    )
    assert group.academic_path() == "Computer Science / BSCS / Semester 1 / A"


def test_group_academic_metadata_is_whitespace_normalized() -> None:
    """Whitespace-only academic metadata is treated as unset, not as a blank label."""
    group = Group(id="g3", name="X", size=10, department="  ", program=" BSIT ")
    assert group.department == ""
    assert group.program == "BSIT"
    assert group.academic_path() == "BSIT"


def test_academic_metadata_does_not_change_scheduling_behavior() -> None:
    """Metadata is descriptive: adding it must not alter a single placement."""
    profile = InstitutionProfile(working_days=[DayOfWeek.MON])
    plain = _single_activity_state(profile, availability_days=[DayOfWeek.MON])
    plain.groups[0] = Group(
        id="g1", name="First Year ICS A", size=40, availability=plain.groups[0].availability
    )

    labelled = _single_activity_state(profile, availability_days=[DayOfWeek.MON])

    plain_result = solve_schedule(plain, operation=OperationType.GENERATE, timeout_seconds=10.0)
    labelled_result = solve_schedule(
        labelled, operation=OperationType.GENERATE, timeout_seconds=10.0
    )

    assert plain_result.status is labelled_result.status
    assert [a.model_dump() for a in plain_result.assignments] == [
        a.model_dump() for a in labelled_result.assignments
    ]


# ---------------------------------------------------------------- persistence


def test_legacy_v2_record_loads_with_the_default_profile(tmp_path: Path) -> None:
    """A record written before the Education expansion keeps its Mon-Fri Jummah week."""
    store_path = tmp_path / "schedule_store.json"
    repo = LocalJsonRepository(store_path)
    repo.initialize_if_empty(build_cs_department_seed())

    raw = json.loads(store_path.read_text(encoding="utf-8"))
    raw["schema_version"] = 2
    raw["active_schedule"].pop("profile", None)
    raw["active_schedule"].pop("subject_requirements", None)
    for activity in raw["active_schedule"]["activities"]:
        activity.pop("subject_requirement_id", None)
    for group in raw["active_schedule"]["groups"]:
        for field in ("department", "program", "academic_level", "section"):
            group.pop(field, None)
    store_path.write_text(json.dumps(raw, indent=2), encoding="utf-8")

    fresh = LocalJsonRepository(store_path)
    assert fresh.read_raw_schema_version() == 2

    loaded = fresh.get_active_schedule()
    assert loaded.profile.working_days == list(DEFAULT_WORKING_DAYS)
    assert [brk.name for brk in loaded.profile.breaks] == [JUMMA_BREAK_NAME]
    assert loaded.subject_requirements == []
    assert all(a.subject_requirement_id is None for a in loaded.activities)
    assert all(g.department == "" for g in loaded.groups)

    assert fresh.migrate_if_needed() == 0
    assert fresh.read_raw_schema_version() == CURRENT_SCHEMA_VERSION
    assert "institution profile and subject requirements" in fresh.list_history()[-1].summary


def test_migration_from_v1_names_every_version_it_crosses(tmp_path: Path) -> None:
    """A v1 record is upgraded straight to the current version in one audited step."""
    store_path = tmp_path / "schedule_store.json"
    repo = LocalJsonRepository(store_path)
    repo.initialize_if_empty(build_cs_department_seed())

    raw = json.loads(store_path.read_text(encoding="utf-8"))
    raw.pop("schema_version", None)
    store_path.write_text(json.dumps(raw, indent=2), encoding="utf-8")

    fresh = LocalJsonRepository(store_path)
    assert fresh.read_raw_schema_version() == LEGACY_SCHEMA_VERSION

    fresh.migrate_if_needed()

    summary = fresh.list_history()[-1].summary
    assert "schema v1" in summary
    assert "co-instructor support" in summary
    assert "institution profile and subject requirements" in summary
    assert fresh.read_raw_schema_version() == CURRENT_SCHEMA_VERSION


def test_a_configured_profile_survives_a_persistence_round_trip(tmp_path: Path) -> None:
    """A six-day college profile is stored and reloaded byte-for-byte."""
    profile = InstitutionProfile(
        name="Example College",
        institution_type=InstitutionType.COLLEGE,
        working_days=[DayOfWeek.MON, DayOfWeek.TUE, DayOfWeek.SAT],
        day_start_slot=0,
        day_end_slot=16,
        default_period_slots=2,
        breaks=[
            jummah_break_window(),
            BreakWindow(name="Morning Assembly", day=DayOfWeek.MON, start_slot=0, end_slot=1),
        ],
    )
    seed = _single_activity_state(profile, availability_days=[DayOfWeek.MON])

    store_path = tmp_path / "college_store.json"
    LocalJsonRepository(store_path).initialize_if_empty(seed)

    reloaded = LocalJsonRepository(store_path).get_active_schedule()
    assert reloaded.profile.model_dump(mode="json") == profile.model_dump(mode="json")


# ---------------------------------------------------------------- regressions


def test_solver_accepts_the_profiles_own_timezone() -> None:
    """Regression: a configurable timezone must be accepted by solver AND validator."""
    profile = InstitutionProfile(working_days=[DayOfWeek.MON], timezone="Asia/Dubai")
    state = _single_activity_state(profile, availability_days=[DayOfWeek.MON])

    result = solve_schedule(state, operation=OperationType.GENERATE, timeout_seconds=10.0)
    assert result.status is SolverOutcomeStatus.OPTIMAL

    candidate = state.model_copy(deep=True)
    candidate.assignments = list(result.assignments)
    checked = validate_schedule(state, candidate, OperationType.GENERATE)
    assert checked.passed is True, checked.errors


def test_stripping_a_subject_requirement_link_counts_as_a_definition_change() -> None:
    """Regression: preservation checks must notice a removed authorization link."""
    from zeroclash.validator.deterministic import _activity_core_signature

    activity = Activity(
        id="a1",
        title="Maths",
        person_id="p1",
        group_id="g1",
        duration_slots=2,
        required_resource_type=ResourceType.LECTURE_HALL,
        subject_requirement_id="req_1",
    )
    stripped = activity.model_copy(update={"subject_requirement_id": None})
    assert _activity_core_signature(activity) != _activity_core_signature(stripped)
