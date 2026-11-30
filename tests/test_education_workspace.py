"""Stage C/D acceptance: build a college and a university timetable from scratch.

These are end-to-end tests of the real services. Nothing is stubbed: the catalog is
created by `SchedulerService.create_institution_workspace`, the timetable is produced
by the real OR-Tools CP-SAT engine through `generate_full_timetable`, and every
resulting placement is re-checked here by hand AND by the independent deterministic
validator.

Acceptance A - college timetable from an empty workspace
Acceptance B - university timetable from an empty workspace
Acceptance D - genuine infeasibility is explained, never faked
Acceptance E - the shipped CS department workspace still loads and runs
"""

from pathlib import Path

import pytest

from zeroclash.data import build_cs_department_seed
from zeroclash.domain.exceptions import EntityNotFoundError, ScheduleValidationError
from zeroclash.domain.models import (
    DayOfWeek,
    InstitutionType,
    OperationType,
    ProposalStatus,
    ResourceType,
    ScheduleState,
    TimeWindow,
    activity_instructor_ids,
)
from zeroclash.domain.requests import (
    AddActivityRequest,
    CreateInstitutionWorkspaceRequest,
    GenerateTimetableRequest,
    InstitutionProfileRequest,
    WorkspaceGroupRequest,
    WorkspaceInstructorRequest,
    WorkspaceResourceRequest,
    WorkspaceSubjectRequest,
)
from zeroclash.repository import LocalJsonRepository
from zeroclash.services.scheduler_service import SchedulerService
from zeroclash.validator.deterministic import (
    analyze_timetable_feasibility,
    validate_schedule,
    validate_workspace_catalog,
)

COLLEGE_DAYS = [
    DayOfWeek.MON,
    DayOfWeek.TUE,
    DayOfWeek.WED,
    DayOfWeek.THU,
    DayOfWeek.FRI,
    DayOfWeek.SAT,
]
UNIVERSITY_DAYS = [
    DayOfWeek.MON,
    DayOfWeek.TUE,
    DayOfWeek.WED,
    DayOfWeek.THU,
    DayOfWeek.FRI,
]


def _service(tmp_path: Path, *, seeded: bool = False) -> tuple[LocalJsonRepository, SchedulerService]:
    """Return a repository and service over a fresh store, optionally pre-seeded."""
    repo = LocalJsonRepository(tmp_path / "store.json")
    if seeded:
        repo.initialize_if_empty(build_cs_department_seed())
    return repo, SchedulerService(repository=repo, generation_timeout_seconds=60.0)


# ---------------------------------------------------------------- Acceptance A


def _college_request(**overrides: object) -> CreateInstitutionWorkspaceRequest:
    """Build the Example College workspace request from the acceptance scenario.

    First Year ICS A and B, First Year Pre-Engineering A, First Year Pre-Medical A,
    First Year I.Com A, and Second Year ICS A, taught Monday to Saturday.
    """
    sections = [
        ("ics_1a", "First Year ICS - A", 45, "ICS", "First Year", "A"),
        ("ics_1b", "First Year ICS - B", 42, "ICS", "First Year", "B"),
        ("preeng_1a", "First Year Pre-Engineering - A", 50, "Pre-Engineering", "First Year", "A"),
        ("premed_1a", "First Year Pre-Medical - A", 48, "Pre-Medical", "First Year", "A"),
        ("icom_1a", "First Year I.Com - A", 38, "I.Com", "First Year", "A"),
        ("ics_2a", "Second Year ICS - A", 40, "ICS", "Second Year", "A"),
    ]
    teachers = [
        ("t_asma", "Ms. Asma Nawaz"),
        ("t_bilal", "Mr. Bilal Ahmed"),
        ("t_farah", "Ms. Farah Siddiqi"),
        ("t_hamza", "Mr. Hamza Tariq"),
        ("t_nadia", "Ms. Nadia Qureshi"),
        ("t_rizwan", "Mr. Rizwan Shah"),
    ]
    rooms = [
        (f"cr_{index}", f"Classroom {index}", ResourceType.LECTURE_HALL, 55)
        for index in range(1, 8)
    ]
    rooms.append(("lab_1", "Computer Lab 1", ResourceType.COMPUTER_LAB, 50))

    # Two subjects per section, each twice a week, plus Computer Science in the lab for
    # the ICS sections. Every subject names its authorized teachers explicitly.
    subjects: list[WorkspaceSubjectRequest] = []
    for index, (group_ref, _, _, program, _, _) in enumerate(sections):
        lead_a = teachers[index % len(teachers)][0]
        lead_b = teachers[(index + 1) % len(teachers)][0]
        subjects.append(
            WorkspaceSubjectRequest(
                client_ref=f"{group_ref}_english",
                subject="English",
                group_ref=group_ref,
                instructor_refs=[lead_a],
                sessions_per_week=2,
                required_resource_type=ResourceType.LECTURE_HALL,
            )
        )
        subjects.append(
            WorkspaceSubjectRequest(
                client_ref=f"{group_ref}_urdu",
                subject="Urdu",
                group_ref=group_ref,
                instructor_refs=[lead_b],
                sessions_per_week=2,
                required_resource_type=ResourceType.LECTURE_HALL,
            )
        )
        if program == "ICS":
            subjects.append(
                WorkspaceSubjectRequest(
                    client_ref=f"{group_ref}_cs",
                    subject="Computer Science",
                    group_ref=group_ref,
                    instructor_refs=[teachers[(index + 2) % len(teachers)][0]],
                    sessions_per_week=1,
                    duration_slots=3,
                    required_resource_type=ResourceType.COMPUTER_LAB,
                )
            )

    payload: dict[str, object] = {
        "profile": InstitutionProfileRequest(
            name="Example College",
            institution_type=InstitutionType.COLLEGE,
            working_days=COLLEGE_DAYS,
            day_start_slot=0,
            day_end_slot=12,
            default_period_slots=2,
        ),
        "instructors": [
            WorkspaceInstructorRequest(
                client_ref=ref, name=name, use_institution_default_availability=True
            )
            for ref, name in teachers
        ],
        "groups": [
            WorkspaceGroupRequest(
                client_ref=ref,
                name=name,
                size=size,
                program=program,
                academic_level=level,
                section=section,
                use_institution_default_availability=True,
            )
            for ref, name, size, program, level, section in sections
        ],
        "resources": [
            WorkspaceResourceRequest(
                client_ref=ref,
                name=name,
                resource_type=kind,
                capacity=capacity,
                use_institution_default_operating_hours=True,
            )
            for ref, name, kind, capacity in rooms
        ],
        "subjects": subjects,
    }
    payload.update(overrides)
    return CreateInstitutionWorkspaceRequest(**payload)  # type: ignore[arg-type]


def _assert_timetable_is_conflict_free(state: ScheduleState) -> None:
    """Re-derive every hard constraint by hand, independently of solver and validator."""
    profile = state.profile
    activities_by_id = {activity.id: activity for activity in state.activities}
    groups_by_id = {group.id: group for group in state.groups}
    resources_by_id = {resource.id: resource for resource in state.resources}

    person_slots: dict[tuple[str, DayOfWeek, int], str] = {}
    group_slots: dict[tuple[str, DayOfWeek, int], str] = {}
    resource_slots: dict[tuple[str, DayOfWeek, int], str] = {}

    assert len(state.assignments) == len(state.activities)

    for assignment in state.assignments:
        activity = activities_by_id[assignment.activity_id]
        group = groups_by_id[activity.group_id]
        room = resources_by_id[assignment.resource_id]

        assert assignment.end_slot - assignment.start_slot == activity.duration_slots
        assert profile.is_working_day(assignment.day)
        assert assignment.start_slot >= profile.day_start_slot
        assert assignment.end_slot <= profile.day_end_slot
        assert (
            profile.blocking_break(
                assignment.day, assignment.start_slot, assignment.end_slot
            )
            is None
        )
        assert room.resource_type is activity.required_resource_type
        assert room.capacity >= group.size

        for slot in range(assignment.start_slot, assignment.end_slot):
            for instructor_id in activity_instructor_ids(activity):
                key = (instructor_id, assignment.day, slot)
                assert key not in person_slots, (
                    f"instructor {instructor_id} double-booked: "
                    f"{person_slots.get(key)} and {activity.id}"
                )
                person_slots[key] = activity.id

            group_key = (group.id, assignment.day, slot)
            assert group_key not in group_slots, (
                f"section {group.id} double-booked: "
                f"{group_slots.get(group_key)} and {activity.id}"
            )
            group_slots[group_key] = activity.id

            for resource_id in assignment.all_resource_ids():
                room_key = (resource_id, assignment.day, slot)
                assert room_key not in resource_slots, (
                    f"room {resource_id} double-booked: "
                    f"{resource_slots.get(room_key)} and {activity.id}"
                )
                resource_slots[room_key] = activity.id


def test_acceptance_a_college_timetable_from_an_empty_workspace(tmp_path: Path) -> None:
    """A six-day college workspace is created and a complete timetable is generated."""
    repo, service = _service(tmp_path)

    setup = service.create_institution_workspace(_college_request(), actor="registrar")

    assert setup.institution_type == "college"
    assert setup.institution_name == "Example College"
    assert setup.revision_number == 1
    assert setup.replaced_existing is False
    assert setup.backup_path is None
    assert setup.people_created == 6
    assert setup.groups_created == 6
    assert setup.resources_created == 8
    assert setup.subject_requirements_created == 15
    # 6 sections x 2 subjects x 2 sessions + 3 ICS sections x 1 CS lab session
    assert setup.activities_created == 27
    assert "No timetable placements were written." in setup.summary

    created = repo.get_active_schedule()
    assert created.assignments == []
    assert created.profile.working_days == COLLEGE_DAYS
    assert created.profile.institution_type is InstitutionType.COLLEGE
    assert created.timezone == created.profile.timezone
    assert all(activity.subject_requirement_id is not None for activity in created.activities)
    assert [entry.operation for entry in repo.list_history()] == ["WORKSPACE"]

    # Python owns every persistent ID; no client_ref leaks into storage.
    request_refs = {"t_asma", "ics_1a", "cr_1", "ics_1a_english"}
    stored_ids = {
        *(p.id for p in created.people),
        *(g.id for g in created.groups),
        *(r.id for r in created.resources),
        *(s.id for s in created.subject_requirements),
    }
    assert not (stored_ids & request_refs)
    assert all(p.id.startswith("inst_") for p in created.people)
    assert all(g.id.startswith("grp_") for g in created.groups)

    proposal = service.generate_full_timetable(
        GenerateTimetableRequest(reason="Build the First and Second Year college timetable")
    )
    assert proposal.operation is OperationType.GENERATE
    assert proposal.solver_status in {"OPTIMAL", "FEASIBLE"}
    assert proposal.validation_passed is True, proposal.validation_errors
    assert proposal.validation_errors == []

    committed = service.approve_proposal(proposal.proposal_id, actor="registrar")
    assert committed.revision_number == 2
    assert len(committed.assignments) == 27

    _assert_timetable_is_conflict_free(committed)

    independent = validate_schedule(
        baseline_state=created,
        candidate_state=committed,
        operation=OperationType.GENERATE,
        locked_activity_ids=set(),
        required_days_by_activity={},
        required_start_slots_by_activity={},
    )
    assert independent.passed is True, independent.errors
    assert "institution_working_days_respected" in independent.checked_constraints

    # Saturday is a schedulable day for this college. The optimizer is not obliged to
    # use it -- 27 classes fit inside Monday-Friday here -- so this asserts only that
    # every placement lies on a configured working day. That the solver WILL place a
    # class on Saturday when it has to is proved in
    # test_institution_profile.test_solver_schedules_on_saturday_for_a_six_day_college.
    assert committed.profile.is_working_day(DayOfWeek.SAT) is True
    assert {a.day for a in committed.assignments} <= set(COLLEGE_DAYS)
    # The narrowed 08:00-14:00 operating window is respected everywhere.
    assert max(a.end_slot for a in committed.assignments) <= 12
    assert min(a.start_slot for a in committed.assignments) >= 0


# ---------------------------------------------------------------- Acceptance B


def _university_request(**overrides: object) -> CreateInstitutionWorkspaceRequest:
    """Build the Example University workspace: a CS department with four sections."""
    sections = [
        ("bscs_1a", "BSCS-1A", 55, "Computer Science", "BSCS", "Semester 1", "A"),
        ("bscs_1b", "BSCS-1B", 52, "Computer Science", "BSCS", "Semester 1", "B"),
        ("bscs_3a", "BSCS-3A", 48, "Computer Science", "BSCS", "Semester 3", "A"),
        ("bsit_5a", "BSIT-5A", 40, "Computer Science", "BSIT", "Semester 5", "A"),
    ]
    teachers = [
        ("p_ayesha", "Dr. Ayesha Siddiqui"),
        ("p_usman", "Dr. Usman Javed"),
        ("p_kamran", "Mr. Kamran Ali"),
        ("p_sana", "Ms. Sana Farooq"),
    ]
    rooms = [
        ("lh_a", "LH-A", ResourceType.LECTURE_HALL, 60),
        ("lh_b", "LH-B", ResourceType.LECTURE_HALL, 60),
        ("lab_a", "LAB-A", ResourceType.COMPUTER_LAB, 60),
        ("sem_1", "SEM-1", ResourceType.SEMINAR_ROOM, 45),
    ]

    subjects: list[WorkspaceSubjectRequest] = []
    for index, (group_ref, _, _, _, program, _, _) in enumerate(sections):
        subjects.append(
            WorkspaceSubjectRequest(
                client_ref=f"{group_ref}_theory",
                subject=f"{program} Core Theory",
                group_ref=group_ref,
                instructor_refs=[teachers[index % len(teachers)][0]],
                sessions_per_week=2,
                duration_slots=2,
                required_resource_type=ResourceType.LECTURE_HALL,
            )
        )
        subjects.append(
            WorkspaceSubjectRequest(
                client_ref=f"{group_ref}_lab",
                subject=f"{program} Programming Lab",
                group_ref=group_ref,
                instructor_refs=[teachers[(index + 1) % len(teachers)][0]],
                co_instructor_refs=[teachers[(index + 2) % len(teachers)][0]],
                sessions_per_week=1,
                duration_slots=3,
                required_resource_type=ResourceType.COMPUTER_LAB,
            )
        )

    payload: dict[str, object] = {
        "profile": InstitutionProfileRequest(
            name="Example University",
            institution_type=InstitutionType.UNIVERSITY,
            working_days=UNIVERSITY_DAYS,
        ),
        "instructors": [
            WorkspaceInstructorRequest(
                client_ref=ref, name=name, use_institution_default_availability=True
            )
            for ref, name in teachers
        ],
        "groups": [
            WorkspaceGroupRequest(
                client_ref=ref,
                name=name,
                size=size,
                department=department,
                program=program,
                academic_level=level,
                section=section,
                use_institution_default_availability=True,
            )
            for ref, name, size, department, program, level, section in sections
        ],
        "resources": [
            WorkspaceResourceRequest(
                client_ref=ref,
                name=name,
                resource_type=kind,
                capacity=capacity,
                use_institution_default_operating_hours=True,
            )
            for ref, name, kind, capacity in rooms
        ],
        "subjects": subjects,
    }
    payload.update(overrides)
    return CreateInstitutionWorkspaceRequest(**payload)  # type: ignore[arg-type]


def test_acceptance_b_university_timetable_uses_the_same_core_engine(tmp_path: Path) -> None:
    """A five-day university workspace is generated by the identical solver path."""
    repo, service = _service(tmp_path)

    setup = service.create_institution_workspace(_university_request(), actor="hod")

    assert setup.institution_type == "university"
    assert setup.groups_created == 4
    assert setup.subject_requirements_created == 8
    assert setup.activities_created == 12  # 4 x (2 theory + 1 lab)

    created = repo.get_active_schedule()
    assert created.groups[0].academic_path() == "Computer Science / BSCS / Semester 1 / A"
    assert created.groups[3].academic_path() == "Computer Science / BSIT / Semester 5 / A"

    # Co-teaching flowed from the subject requirement into every expanded lab session.
    lab_activities = [a for a in created.activities if "Programming Lab" in a.title]
    assert len(lab_activities) == 4
    assert all(len(a.co_person_ids) == 1 for a in lab_activities)

    proposal = service.generate_full_timetable(
        GenerateTimetableRequest(reason="Build the Computer Science department timetable")
    )
    assert proposal.solver_status in {"OPTIMAL", "FEASIBLE"}
    assert proposal.validation_passed is True, proposal.validation_errors

    committed = service.approve_proposal(proposal.proposal_id, actor="hod")
    assert len(committed.assignments) == 12
    _assert_timetable_is_conflict_free(committed)

    # Saturday is not a working day here, and Jummah is still protected.
    assert not any(a.day is DayOfWeek.SAT for a in committed.assignments)
    for assignment in committed.assignments:
        if assignment.day is DayOfWeek.FRI:
            assert set(range(assignment.start_slot, assignment.end_slot)).isdisjoint(
                {10, 11, 12}
            )


# ---------------------------------------------------------------- overwrite safety


def test_an_existing_workspace_is_never_replaced_without_explicit_confirmation(
    tmp_path: Path,
) -> None:
    """The refusal names the institution and the data that would stop being active."""
    repo, service = _service(tmp_path, seeded=True)
    before = repo.get_active_schedule()

    with pytest.raises(ScheduleValidationError) as exc_info:
        service.create_institution_workspace(_college_request())

    message = " ".join(exc_info.value.errors)
    assert "Computer Science Department" in message
    assert "10 class(es)" in message
    assert "confirm_replace_existing=true" in message

    after = repo.get_active_schedule()
    assert after.model_dump(mode="json") == before.model_dump(mode="json")
    assert [entry.operation for entry in repo.list_history()] == ["SEED"]


def test_confirmed_replacement_backs_up_the_previous_record_and_keeps_history(
    tmp_path: Path,
) -> None:
    """A confirmed replacement is recoverable and leaves the audit trail intact."""
    repo, service = _service(tmp_path, seeded=True)

    staged = service.propose_add(
        AddActivityRequest(
            title="Elective Seminar",
            person_id="inst_kamran",
            group_id="grp_bscs_6a",
            duration_slots=2,
            required_resource_type=ResourceType.SEMINAR_ROOM,
        )
    )
    assert repo.get_proposal(staged.proposal_id).status is ProposalStatus.PENDING

    setup = service.create_institution_workspace(
        _college_request(confirm_replace_existing=True), actor="registrar"
    )

    assert setup.replaced_existing is True
    assert setup.backup_path is not None
    backup = Path(setup.backup_path)
    assert backup.exists()
    assert "Computer Science Department" in backup.read_text(encoding="utf-8")

    history = [entry.operation for entry in repo.list_history()]
    assert history == ["SEED", "WORKSPACE"]
    assert repo.get_active_schedule().profile.name == "Example College"
    # A proposal fingerprinted against the old institution is failed closed.
    assert repo.get_proposal(staged.proposal_id).status is ProposalStatus.STALE


def test_an_empty_store_is_not_treated_as_an_existing_workspace(tmp_path: Path) -> None:
    """Creating the very first workspace needs no replacement confirmation."""
    repo, service = _service(tmp_path)
    setup = service.create_institution_workspace(_university_request())
    assert setup.replaced_existing is False
    assert repo.get_active_schedule().profile.name == "Example University"


# ---------------------------------------------------------------- no invented data


def test_an_instructor_without_availability_raises_a_focused_question(tmp_path: Path) -> None:
    """Missing availability is asked about, never invented, and nothing is written."""
    _, service = _service(tmp_path)
    request = _university_request()
    request.instructors[0] = WorkspaceInstructorRequest(
        client_ref=request.instructors[0].client_ref, name="Dr. Ayesha Siddiqui"
    )

    with pytest.raises(ScheduleValidationError) as exc_info:
        service.create_institution_workspace(request)

    message = " ".join(exc_info.value.errors)
    assert "never invents availability" in message
    assert "use_institution_default_availability=true" in message
    assert "Example University" in message


def test_a_room_without_operating_hours_raises_a_focused_question(tmp_path: Path) -> None:
    """A room's opening hours are institutional fact, not a default to guess."""
    _, service = _service(tmp_path)
    request = _university_request()
    request.resources[0] = WorkspaceResourceRequest(
        client_ref=request.resources[0].client_ref,
        name="LH-A",
        resource_type=ResourceType.LECTURE_HALL,
        capacity=60,
    )

    with pytest.raises(ScheduleValidationError) as exc_info:
        service.create_institution_workspace(request)

    assert "never invents them" in " ".join(exc_info.value.errors)


def test_a_subject_with_no_authorized_instructor_is_rejected_outright() -> None:
    """ZeroClash never infers who may teach a subject."""
    with pytest.raises(Exception) as exc_info:
        WorkspaceSubjectRequest(
            client_ref="s1",
            subject="Mathematics",
            group_ref="g1",
            instructor_refs=[],
            required_resource_type=ResourceType.LECTURE_HALL,
        )
    assert "instructor_refs" in str(exc_info.value)


def test_two_instructors_with_the_same_name_are_not_silently_created(tmp_path: Path) -> None:
    """An ambiguous name is a question, not two phantom staff records."""
    _, service = _service(tmp_path)
    request = _university_request()
    request.instructors[1] = WorkspaceInstructorRequest(
        client_ref=request.instructors[1].client_ref,
        name="Dr. Ayesha Siddiqui",
        use_institution_default_availability=True,
    )

    with pytest.raises(ScheduleValidationError, match="ambiguous name"):
        service.create_institution_workspace(request)


# ---------------------------------------------------------------- Acceptance D


def test_acceptance_d_a_room_too_small_for_every_section_blocks_creation(
    tmp_path: Path,
) -> None:
    """The blocking constraint is named with the real capacity arithmetic."""
    _, service = _service(tmp_path)
    request = _university_request()
    request.resources = [
        WorkspaceResourceRequest(
            client_ref="lh_tiny",
            name="LH-Tiny",
            resource_type=ResourceType.LECTURE_HALL,
            capacity=10,
            use_institution_default_operating_hours=True,
        ),
        WorkspaceResourceRequest(
            client_ref="lab_a",
            name="LAB-A",
            resource_type=ResourceType.COMPUTER_LAB,
            capacity=60,
            use_institution_default_operating_hours=True,
        ),
    ]

    with pytest.raises(ScheduleValidationError) as exc_info:
        service.create_institution_workspace(request)

    message = " ".join(exc_info.value.errors)
    assert "capacity >= 55" in message
    assert "can never be placed" in message


def test_acceptance_d_more_weekly_classes_than_slots_blocks_creation(tmp_path: Path) -> None:
    """A section demanding more periods than the week offers is refused with the count."""
    _, service = _service(tmp_path)
    request = _college_request()
    # One section, one subject, far more sessions than the short college week allows.
    request.profile = InstitutionProfileRequest(
        name="Overloaded College",
        institution_type=InstitutionType.COLLEGE,
        working_days=[DayOfWeek.MON],
        day_start_slot=0,
        day_end_slot=4,
        default_period_slots=2,
    )
    request.groups = [
        WorkspaceGroupRequest(
            client_ref="g1",
            name="First Year ICS - A",
            size=20,
            use_institution_default_availability=True,
        )
    ]
    request.subjects = [
        WorkspaceSubjectRequest(
            client_ref="s1",
            subject="Mathematics",
            group_ref="g1",
            instructor_refs=["t_asma"],
            sessions_per_week=5,
            duration_slots=2,
            required_resource_type=ResourceType.LECTURE_HALL,
        )
    ]

    with pytest.raises(ScheduleValidationError) as exc_info:
        service.create_institution_workspace(request)

    message = " ".join(exc_info.value.errors)
    assert "needs 10 teaching slot(s) per week" in message
    assert "only 4 schedulable slot(s)" in message


def test_feasibility_analysis_reports_nothing_for_a_satisfiable_workspace(
    tmp_path: Path,
) -> None:
    """A counting pre-check must not invent blockers for a workspace that solves."""
    repo, service = _service(tmp_path)
    service.create_institution_workspace(_university_request())
    state = repo.get_active_schedule()

    assert analyze_timetable_feasibility(state) == []
    assert validate_workspace_catalog(state).passed is True


def test_infeasible_generation_is_reported_as_infeasible_not_as_success(
    tmp_path: Path,
) -> None:
    """When OR-Tools proves a timetable impossible, no proposal is approvable."""
    repo, service = _service(tmp_path)
    service.create_institution_workspace(_university_request())
    state = repo.get_active_schedule()

    # Confine every instructor and section to one Monday morning window that cannot
    # hold the whole week's teaching: a genuine, solver-proven infeasibility.
    narrow = [TimeWindow(day=DayOfWeek.MON, start_slot=0, end_slot=4)]
    squeezed = state.model_copy(deep=True)
    squeezed.people = [p.model_copy(update={"availability": narrow}) for p in squeezed.people]
    squeezed.groups = [g.model_copy(update={"availability": narrow}) for g in squeezed.groups]
    repo.initialize_workspace(squeezed, actor="test", summary="Squeezed availability.")

    proposal = service.generate_full_timetable(
        GenerateTimetableRequest(reason="Attempt the impossible timetable")
    )

    assert proposal.solver_status == "INFEASIBLE"
    assert proposal.validation_passed is False
    assert proposal.status is ProposalStatus.REJECTED
    assert proposal.solver_message
    assert repo.get_active_schedule().assignments == []

    # An unapprovable outcome is never persisted as a proposal at all, so there is
    # nothing a later commit could pick up and mistake for an approved timetable.
    with pytest.raises(EntityNotFoundError):
        repo.get_proposal(proposal.proposal_id)
    with pytest.raises(EntityNotFoundError):
        service.approve_proposal(proposal.proposal_id, actor="hod")


# ---------------------------------------------------------------- Acceptance E


def test_acceptance_e_the_shipped_cs_department_workspace_still_loads_and_runs(
    tmp_path: Path,
) -> None:
    """The existing demo keeps working untouched: its profile, timetable, and ADD path."""
    repo, service = _service(tmp_path, seeded=True)
    state = repo.get_active_schedule()

    assert state.profile.name == "Computer Science Department"
    assert state.profile.institution_type is InstitutionType.UNIVERSITY
    assert state.profile.working_days == UNIVERSITY_DAYS
    assert len(state.activities) == 10
    assert len(state.assignments) == 10

    _assert_timetable_is_conflict_free(state)
    no_op = validate_schedule(
        state,
        state,
        OperationType.UPDATE,
        target_activity_id=state.activities[0].id,
    )
    assert no_op.passed is True, no_op.errors

    proposal = service.propose_add(
        AddActivityRequest(
            title="Advanced Algorithms Seminar",
            person_id="inst_kamran",
            group_id="grp_bscs_6a",
            duration_slots=2,
            required_resource_type=ResourceType.SEMINAR_ROOM,
        )
    )
    assert proposal.validation_passed is True, proposal.validation_errors
    committed = service.approve_proposal(proposal.proposal_id, actor="judge")
    assert committed.revision_number == 2
    assert len(committed.assignments) == 11
    _assert_timetable_is_conflict_free(committed)


# ------------------------------------------------- agent replacement authorization


def test_the_agent_cannot_authorize_replacing_a_workspace_by_itself(tmp_path: Path) -> None:
    """Regression: a model-supplied confirm flag is never sufficient authorization."""
    from zeroclash.agent.tools import AgentToolExecutor

    repo, service = _service(tmp_path, seeded=True)
    executor = AgentToolExecutor(scheduler_service=service, execution_mode="autonomous")
    executor.start_new_turn(execution_mode="autonomous")
    arguments = _college_request(confirm_replace_existing=True).model_dump(mode="json")

    refused = executor.execute_tool("create_institution_workspace", arguments, call_id="c1")

    assert refused.payload["ok"] is False
    assert refused.payload["error_type"] == "HumanAuthorizationRequiredError"
    assert repo.get_active_schedule().profile.name == "Computer Science Department"
    assert [e.operation for e in repo.list_history()] == ["SEED"]

    executor.start_new_turn(
        execution_mode="autonomous", allow_workspace_replace_authorized=True
    )
    allowed = executor.execute_tool("create_institution_workspace", arguments, call_id="c2")

    assert allowed.payload["ok"] is True, allowed.payload
    assert allowed.payload["committed"] is True
    assert allowed.payload["timetable_generated"] is False
    assert repo.get_active_schedule().profile.name == "Example College"


def test_workspace_creation_is_refused_in_human_approval_mode(tmp_path: Path) -> None:
    """There is no proposal to approve, so approval mode must not commit one."""
    from zeroclash.agent.tools import AgentToolExecutor

    repo, service = _service(tmp_path)
    executor = AgentToolExecutor(scheduler_service=service, execution_mode="approval")
    executor.start_new_turn(execution_mode="approval")

    outcome = executor.execute_tool(
        "create_institution_workspace",
        _college_request().model_dump(mode="json"),
        call_id="c1",
    )

    assert outcome.payload["ok"] is False
    assert outcome.payload["error_type"] == "HumanApprovalRequiredError"
    assert repo.describe_existing_workspace() is None
