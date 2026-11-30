"""Stage 2 distribution of repeated weekly sessions (soft preference, real CP-SAT)."""

from collections import defaultdict
from collections.abc import Callable
from pathlib import Path

import pytest

from test_education_workspace import (
    _assert_timetable_is_conflict_free,
    _college_request,
    _service,
    _university_request,
)
from zeroclash.domain.models import (
    SLOTS_PER_DAY,
    Activity,
    DayOfWeek,
    Group,
    Person,
    Resource,
    ResourceType,
    ScheduleState,
    TimeWindow,
)
from zeroclash.domain.requests import (
    CreateInstitutionWorkspaceRequest,
    GenerateTimetableRequest,
)
from zeroclash.solver import SolverOutcomeStatus, solve_schedule


def _state(activities: list[Activity], windows: list[TimeWindow]) -> ScheduleState:
    """One instructor, one group, one room, all open only in `windows`."""
    return ScheduleState(
        revision_number=1,
        timezone="Asia/Karachi",
        people=[Person(id="p1", name="Dr. One", role="regular_faculty", availability=windows)],
        groups=[Group(id="g1", name="BSCS-1A", size=10, availability=windows)],
        resources=[
            Resource(
                id="r1",
                name="LH-101",
                resource_type=ResourceType.LECTURE_HALL,
                capacity=20,
                operating_hours=windows,
            )
        ],
        activities=activities,
        assignments=[],
    )


def _session(
    activity_id: str,
    requirement_id: str | None,
    *,
    preferred_days: list[DayOfWeek] | None = None,
) -> Activity:
    """Every session shares one title, so only the requirement ID can link them."""
    return Activity(
        id=activity_id,
        title="Databases",
        person_id="p1",
        group_id="g1",
        subject_requirement_id=requirement_id,
        duration_slots=2,
        required_resource_type=ResourceType.LECTURE_HALL,
        preferred_days=preferred_days or [],
    )


def _window(day: DayOfWeek, start: int = 0, end: int = SLOTS_PER_DAY) -> TimeWindow:
    return TimeWindow(day=day, start_slot=start, end_slot=end)


@pytest.mark.parametrize(
    "request_factory", [_college_request, _university_request], ids=["college", "university"]
)
def test_generated_timetable_spreads_repeated_sessions_across_days(
    tmp_path: Path, request_factory: Callable[[], CreateInstitutionWorkspaceRequest]
) -> None:
    _, service = _service(tmp_path)
    service.create_institution_workspace(request_factory(), actor="registrar")

    proposal = service.generate_full_timetable(GenerateTimetableRequest(reason="Build"))
    assert proposal.validation_passed is True, proposal.validation_errors
    committed = service.approve_proposal(proposal.proposal_id, actor="registrar")
    _assert_timetable_is_conflict_free(committed)

    day_by_activity = {a.activity_id: a.day for a in committed.assignments}
    days_by_subject: dict[tuple[str, str | None], list[DayOfWeek]] = defaultdict(list)
    for activity in committed.activities:
        key = (activity.group_id, activity.subject_requirement_id)
        days_by_subject[key].append(day_by_activity[activity.id])

    repeated = {key: days for key, days in days_by_subject.items() if len(days) > 1}
    assert repeated, "the scenario must contain repeated weekly subjects"
    for key, days in repeated.items():
        assert len(set(days)) == len(days), f"{key} is clustered on {days}"


def test_shared_preferred_day_does_not_cluster_repeated_sessions() -> None:
    activities = [
        _session(f"a{i}", "req_db", preferred_days=[DayOfWeek.MON]) for i in range(3)
    ]
    state = _state(activities, [_window(d) for d in list(DayOfWeek)[:4]])

    result = solve_schedule(state)

    assert result.status is SolverOutcomeStatus.OPTIMAL
    days = [a.day for a in result.assignments]
    assert len(set(days)) == 3
    assert DayOfWeek.MON in days


def test_same_day_fallback_avoids_back_to_back_when_there_is_room() -> None:
    state = _state(
        [_session("a1", "req_db"), _session("a2", "req_db")],
        [_window(DayOfWeek.MON, 0, 6)],
    )

    result = solve_schedule(state)

    assert result.status is SolverOutcomeStatus.OPTIMAL
    first, second = sorted(result.assignments, key=lambda a: a.start_slot)
    assert first.day == second.day == DayOfWeek.MON
    assert first.end_slot < second.start_slot


def test_same_day_fallback_allows_back_to_back_when_unavoidable() -> None:
    state = _state(
        [_session("a1", "req_db"), _session("a2", "req_db")],
        [_window(DayOfWeek.MON, 0, 4)],
    )

    result = solve_schedule(state)

    assert result.status is SolverOutcomeStatus.OPTIMAL
    assert sorted((a.day, a.start_slot) for a in result.assignments) == [
        (DayOfWeek.MON, 0),
        (DayOfWeek.MON, 2),
    ]


@pytest.mark.parametrize(
    "requirement_ids", [(None, None), ("req_a", "req_b")], ids=["no-requirement", "distinct"]
)
def test_single_session_activities_are_not_penalized(
    requirement_ids: tuple[str | None, str | None],
) -> None:
    """Identical titles never link activities: both keep their shared preferred day."""
    activities = [
        _session(f"a{i}", requirement_id, preferred_days=[DayOfWeek.TUE])
        for i, requirement_id in enumerate(requirement_ids)
    ]
    state = _state(activities, [_window(DayOfWeek.MON), _window(DayOfWeek.TUE)])

    result = solve_schedule(state)

    assert result.status is SolverOutcomeStatus.OPTIMAL
    assert {a.day for a in result.assignments} == {DayOfWeek.TUE}
    assert result.preference_score == 20
