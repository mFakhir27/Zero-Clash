"""Acceptance C: faculty absence recovery with verified eligible substitutes.

Every alternative returned by `propose_recovery_alternatives` is produced by a real
OR-Tools solve and must pass the independent deterministic validator. These tests
prove four things that matter more than the happy path:

* a replacement instructor is only ever drawn from the subject requirement's
  explicitly authorized pool;
* an unauthorized substitution is rejected by the independent validator even when the
  proposal claims it was approved;
* unrelated classes are never silently moved; and
* when nothing solves, the plan says so instead of presenting a timetable.
"""

from pathlib import Path

import pytest

from zeroclash.domain.exceptions import ScheduleValidationError
from zeroclash.domain.models import (
    DayOfWeek,
    EntityUnavailability,
    InstitutionProfile,
    InstructorSubstitution,
    OperationType,
    Person,
    ProposalStatus,
    Resource,
    ResourceType,
    ScheduleState,
    SubjectRequirement,
    TimeWindow,
    activity_instructor_ids,
    expand_subject_requirements,
)
from zeroclash.domain.requests import RepairScheduleRequest
from zeroclash.repository import LocalJsonRepository
from zeroclash.services.scheduler_service import SchedulerService
from zeroclash.solver.engine import solve_schedule
from zeroclash.validator.deterministic import CHECKED_CONSTRAINTS, validate_schedule

WEEK = [DayOfWeek.MON, DayOfWeek.TUE, DayOfWeek.WED]


def _windows(days: list[DayOfWeek], start: int = 0, end: int = 8) -> list[TimeWindow]:
    """Return availability windows across the given days."""
    return [TimeWindow(day=day, start_slot=start, end_slot=end) for day in days]


def _department(
    *,
    cover_available: bool = True,
    with_requirements: bool = True,
) -> ScheduleState:
    """Build a small department where Dr. Nadia leads Databases and Mr. Omar may cover.

    `cover_available=False` makes the authorized substitute unavailable, so the
    substitution strategy genuinely cannot apply.
    `with_requirements=False` removes the subject requirements entirely, so no
    instructor is explicitly authorized for anything.
    """
    profile = InstitutionProfile(
        name="Example University",
        working_days=WEEK,
        day_start_slot=0,
        day_end_slot=8,
        breaks=[],
    )
    people = [
        Person(id="inst_nadia", name="Dr. Nadia Qureshi", availability=_windows(WEEK)),
        Person(
            id="inst_omar",
            name="Mr. Omar Sheikh",
            availability=_windows(WEEK) if cover_available else _windows([DayOfWeek.WED]),
        ),
        Person(id="inst_zara", name="Ms. Zara Iqbal", availability=_windows(WEEK)),
    ]
    groups_source = [("grp_a", "BSCS-1A", 40), ("grp_b", "BSCS-3A", 35)]
    from zeroclash.domain.models import Group

    groups = [
        Group(id=gid, name=name, size=size, availability=_windows(WEEK))
        for gid, name, size in groups_source
    ]
    resources = [
        Resource(
            id="room_1",
            name="LH-1",
            resource_type=ResourceType.LECTURE_HALL,
            capacity=45,
            operating_hours=_windows(WEEK),
        ),
        Resource(
            id="room_2",
            name="LH-2",
            resource_type=ResourceType.LECTURE_HALL,
            capacity=45,
            operating_hours=_windows(WEEK),
        ),
    ]
    requirements = [
        SubjectRequirement(
            id="req_db",
            subject="Database Systems",
            group_id="grp_a",
            # Dr. Nadia leads; Mr. Omar is explicitly authorized to cover.
            instructor_ids=["inst_nadia", "inst_omar"],
            sessions_per_week=1,
            duration_slots=2,
            required_resource_type=ResourceType.LECTURE_HALL,
        ),
        SubjectRequirement(
            id="req_net",
            subject="Computer Networks",
            group_id="grp_b",
            # Only Ms. Zara is authorized here: nobody may cover for her.
            instructor_ids=["inst_zara"],
            sessions_per_week=1,
            duration_slots=2,
            required_resource_type=ResourceType.LECTURE_HALL,
        ),
    ]
    groups_by_id = {group.id: group for group in groups}
    activities = expand_subject_requirements(requirements, groups_by_id=groups_by_id)
    if not with_requirements:
        requirements = []
        activities = [a.model_copy(update={"subject_requirement_id": None}) for a in activities]

    return ScheduleState(
        revision_number=1,
        timezone=profile.timezone,
        profile=profile,
        people=people,
        groups=groups,
        resources=resources,
        subject_requirements=requirements,
        activities=activities,
        assignments=[],
    )


def _scheduled_department(tmp_path: Path, **kwargs: bool) -> tuple[LocalJsonRepository, SchedulerService]:
    """Create the department, solve its timetable with OR-Tools, and commit it."""
    state = _department(**kwargs)
    solved = solve_schedule(
        state.model_copy(deep=True),
        operation=OperationType.GENERATE,
        timeout_seconds=20.0,
    )
    assert solved.status.value in {"OPTIMAL", "FEASIBLE"}, solved.message
    state.assignments = list(solved.assignments)

    repo = LocalJsonRepository(tmp_path / "store.json")
    repo.initialize_if_empty(state)
    return repo, SchedulerService(repository=repo, solver_timeout_seconds=20.0)


def _absence_of(repo: LocalJsonRepository, person_id: str) -> RepairScheduleRequest:
    """Return a repair request making `person_id` unavailable for their whole class."""
    state = repo.get_active_schedule()
    activity = next(a for a in state.activities if a.person_id == person_id)
    assignment = next(a for a in state.assignments if a.activity_id == activity.id)
    return RepairScheduleRequest(
        reason=f"{person_id} is absent",
        unavailable_people=[
            EntityUnavailability(
                entity_id=person_id,
                windows=[
                    TimeWindow(
                        day=assignment.day,
                        start_slot=assignment.start_slot,
                        end_slot=assignment.end_slot,
                    )
                ],
            )
        ],
    )


# ---------------------------------------------------------------- Acceptance C


def test_acceptance_c_absence_recovers_via_an_authorized_substitute(tmp_path: Path) -> None:
    """Dr. Nadia's absence is covered by Mr. Omar, who the subject requirement authorizes."""
    repo, service = _scheduled_department(tmp_path)
    before = repo.get_active_schedule()
    request = _absence_of(repo, "inst_nadia")

    plan = service.propose_recovery_alternatives(request)

    assert plan.has_options is True
    assert plan.base_revision == before.revision_number
    affected = plan.affected_activity_ids
    assert len(affected) == 1

    substitution_option = plan.alternatives[0]
    context = substitution_option.repair_context
    assert context is not None
    assert context.strategy == "SUBSTITUTE_INSTRUCTOR"
    assert len(context.authorized_substitutions) == 1

    swap = context.authorized_substitutions[0]
    assert swap.activity_id == affected[0]
    assert swap.from_person_id == "inst_nadia"
    assert swap.to_person_id == "inst_omar"
    assert swap.subject_requirement_id == "req_db"

    assert substitution_option.solver_status in {"OPTIMAL", "FEASIBLE"}
    assert substitution_option.validation_passed is True
    assert substitution_option.validation_errors == []
    assert "Mr. Omar Sheikh" in substitution_option.summary

    # The active schedule is untouched until something is approved.
    assert repo.get_active_schedule().model_dump(mode="json") == before.model_dump(mode="json")

    committed = service.approve_proposal(substitution_option.proposal_id, actor="hod")
    assert committed.revision_number == 2

    covered = next(a for a in committed.activities if a.id == affected[0])
    assert covered.person_id == "inst_omar"
    assert covered.subject_requirement_id == "req_db"

    # Unrelated classes kept their exact placement and their own instructor.
    before_by_id = {a.activity_id: a for a in before.assignments}
    for assignment in committed.assignments:
        if assignment.activity_id == affected[0]:
            continue
        assert assignment.placement_signature() == before_by_id[
            assignment.activity_id
        ].placement_signature()
    for activity in committed.activities:
        if activity.id == affected[0]:
            continue
        original = next(a for a in before.activities if a.id == activity.id)
        assert activity.model_dump() == original.model_dump()


def test_the_substitute_keeps_the_class_in_its_original_slot(tmp_path: Path) -> None:
    """Covering in place is the least disruptive option, so the time must not change."""
    repo, service = _scheduled_department(tmp_path)
    before = repo.get_active_schedule()
    activity_id = next(a.id for a in before.activities if a.person_id == "inst_nadia")
    original = next(a for a in before.assignments if a.activity_id == activity_id)

    plan = service.propose_recovery_alternatives(_absence_of(repo, "inst_nadia"))
    option = plan.alternatives[0]
    new_placement = next(
        a for a in option.proposed_state.assignments if a.activity_id == activity_id
    )

    assert new_placement.day is original.day
    assert new_placement.start_slot == original.start_slot
    assert option.moved_activity_ids == []


def test_a_subject_with_only_one_authorized_instructor_cannot_be_covered(
    tmp_path: Path,
) -> None:
    """Ms. Zara is the only authorized lead for Networks, so cover is impossible."""
    repo, service = _scheduled_department(tmp_path)

    plan = service.propose_recovery_alternatives(_absence_of(repo, "inst_zara"))

    strategies = [
        option.repair_context.strategy
        for option in plan.alternatives
        if option.repair_context is not None
    ]
    assert "SUBSTITUTE_INSTRUCTOR" not in strategies
    assert any(
        "SUBSTITUTE_INSTRUCTOR: no authorized" in reason
        for reason in plan.rejected_strategies
    )
    # Rescheduling in time is still available and is genuinely validated.
    assert "RESCHEDULE_AFFECTED" in strategies
    assert all(option.validation_passed for option in plan.alternatives)


def test_an_unavailable_substitute_is_not_offered(tmp_path: Path) -> None:
    """Eligibility requires being free at that exact time, not merely being authorized."""
    repo, service = _scheduled_department(tmp_path, cover_available=False)

    plan = service.propose_recovery_alternatives(_absence_of(repo, "inst_nadia"))

    for option in plan.alternatives:
        assert option.repair_context is not None
        assert option.repair_context.strategy != "SUBSTITUTE_INSTRUCTOR"


def test_an_activity_without_a_subject_requirement_has_no_authorized_substitute(
    tmp_path: Path,
) -> None:
    """With no recorded authorization, ZeroClash will not pick a replacement at all."""
    repo, service = _scheduled_department(tmp_path, with_requirements=False)

    plan = service.propose_recovery_alternatives(_absence_of(repo, "inst_nadia"))

    for option in plan.alternatives:
        assert option.repair_context is not None
        assert option.repair_context.strategy != "SUBSTITUTE_INSTRUCTOR"
        assert option.repair_context.authorized_substitutions == []


def test_unaffected_classes_are_never_moved_without_permission(tmp_path: Path) -> None:
    """A recovery plan built without allow_move_others never displaces other classes."""
    repo, service = _scheduled_department(tmp_path)
    before = repo.get_active_schedule()
    request = _absence_of(repo, "inst_nadia")
    assert request.allow_move_others is False

    plan = service.propose_recovery_alternatives(request)

    affected = set(plan.affected_activity_ids)
    before_by_id = {a.activity_id: a for a in before.assignments}
    for option in plan.alternatives:
        for assignment in option.proposed_state.assignments:
            if assignment.activity_id in affected:
                continue
            assert assignment.placement_signature() == before_by_id[
                assignment.activity_id
            ].placement_signature()
    assert any(
        "RESCHEDULE_WITH_DISPLACEMENT: not attempted" in reason
        for reason in plan.rejected_strategies
    )


def test_approving_one_alternative_makes_the_others_stale(tmp_path: Path) -> None:
    """Several options may be staged, but only one can ever be committed."""
    repo, service = _scheduled_department(tmp_path)

    plan = service.propose_recovery_alternatives(_absence_of(repo, "inst_nadia"))
    assert len(plan.alternatives) >= 2
    for option in plan.alternatives:
        assert repo.get_proposal(option.proposal_id).status is ProposalStatus.PENDING

    chosen, *rest = plan.alternatives
    service.approve_proposal(chosen.proposal_id, actor="hod")

    assert repo.get_proposal(chosen.proposal_id).status is ProposalStatus.APPROVED
    for option in rest:
        assert repo.get_proposal(option.proposal_id).status is ProposalStatus.STALE
        with pytest.raises(Exception):
            service.approve_proposal(option.proposal_id, actor="hod")


def test_no_affected_class_means_no_recovery_is_invented(tmp_path: Path) -> None:
    """An absence outside teaching hours produces an empty plan, not a fake repair."""
    repo, service = _scheduled_department(tmp_path)
    request = RepairScheduleRequest(
        reason="Dr. Nadia is away on Wednesday evening",
        unavailable_people=[
            EntityUnavailability(
                entity_id="inst_nadia",
                windows=[TimeWindow(day=DayOfWeek.WED, start_slot=18, end_slot=20)],
            )
        ],
    )

    plan = service.propose_recovery_alternatives(request)

    assert plan.has_options is False
    assert plan.affected_activity_ids == []
    assert "no recovery is needed" in plan.summary


def test_an_unrecoverable_absence_reports_why_rather_than_inventing_a_timetable(
    tmp_path: Path,
) -> None:
    """When nothing solves, every attempted strategy explains itself."""
    repo, service = _scheduled_department(tmp_path)
    state = repo.get_active_schedule()
    activity = next(a for a in state.activities if a.person_id == "inst_zara")

    # Ms. Zara is the only authorized lead for Networks and is now unavailable all week,
    # so neither substitution nor rescheduling can work.
    request = RepairScheduleRequest(
        reason="Ms. Zara is absent all week",
        unavailable_people=[
            EntityUnavailability(
                entity_id="inst_zara",
                windows=_windows(WEEK),
            )
        ],
        affected_activity_ids=[activity.id],
    )

    plan = service.propose_recovery_alternatives(request)

    assert plan.has_options is False
    assert plan.alternatives == []
    assert "will not present an unsolved or unvalidated timetable" in plan.summary
    assert len(plan.rejected_strategies) >= 2
    assert repo.get_active_schedule().assignments == state.assignments


# ------------------------------------------------- independent authorization


def test_validator_rejects_a_substitution_to_an_unauthorized_instructor(
    tmp_path: Path,
) -> None:
    """A hand-forged substitution is caught by the validator, not trusted."""
    repo, _ = _scheduled_department(tmp_path)
    baseline = repo.get_active_schedule()
    activity = next(a for a in baseline.activities if a.person_id == "inst_nadia")
    assignment = next(a for a in baseline.assignments if a.activity_id == activity.id)

    # Ms. Zara is NOT in req_db.instructor_ids, so she may not lead Database Systems.
    candidate = baseline.model_copy(deep=True)
    candidate.activities = [
        a.model_copy(update={"person_id": "inst_zara"}) if a.id == activity.id else a
        for a in candidate.activities
    ]

    result = validate_schedule(
        baseline_state=baseline,
        candidate_state=candidate,
        operation=OperationType.REPAIR,
        affected_activity_ids={activity.id},
        extra_unavailability=RepairScheduleRequest(
            reason="absence",
            unavailable_people=[
                EntityUnavailability(
                    entity_id="inst_nadia",
                    windows=[
                        TimeWindow(
                            day=assignment.day,
                            start_slot=assignment.start_slot,
                            end_slot=assignment.end_slot,
                        )
                    ],
                )
            ],
        ),
        authorized_substitutions=[
            InstructorSubstitution(
                activity_id=activity.id,
                from_person_id="inst_nadia",
                to_person_id="inst_zara",
                subject_requirement_id="req_db",
            )
        ],
    )

    assert result.passed is False
    assert any(
        "is not an authorized instructor for 'Database Systems'" in err
        for err in result.errors
    )


def test_validator_rejects_a_substitution_on_an_unaffected_activity(tmp_path: Path) -> None:
    """A repair may not quietly reassign a class the disruption never touched."""
    repo, _ = _scheduled_department(tmp_path)
    baseline = repo.get_active_schedule()
    nadia_activity = next(a for a in baseline.activities if a.person_id == "inst_nadia")
    assignment = next(a for a in baseline.assignments if a.activity_id == nadia_activity.id)

    candidate = baseline.model_copy(deep=True)
    candidate.activities = [
        a.model_copy(update={"person_id": "inst_omar"}) if a.id == nadia_activity.id else a
        for a in candidate.activities
    ]

    result = validate_schedule(
        baseline_state=baseline,
        candidate_state=candidate,
        operation=OperationType.REPAIR,
        # The disruption is declared against a DIFFERENT class.
        affected_activity_ids={
            next(a.id for a in baseline.activities if a.person_id == "inst_zara")
        },
        extra_unavailability=RepairScheduleRequest(
            reason="absence",
            unavailable_people=[
                EntityUnavailability(
                    entity_id="inst_zara",
                    windows=[
                        TimeWindow(
                            day=assignment.day,
                            start_slot=assignment.start_slot,
                            end_slot=assignment.end_slot,
                        )
                    ],
                )
            ],
        ),
        authorized_substitutions=[
            InstructorSubstitution(
                activity_id=nadia_activity.id,
                from_person_id="inst_nadia",
                to_person_id="inst_omar",
                subject_requirement_id="req_db",
            )
        ],
    )

    assert result.passed is False
    assert any("did not affect" in err for err in result.errors)


def test_validator_still_forbids_every_other_definition_change_during_repair(
    tmp_path: Path,
) -> None:
    """The substitution exception is narrow: only person_id, only where authorized."""
    repo, _ = _scheduled_department(tmp_path)
    baseline = repo.get_active_schedule()
    activity = next(a for a in baseline.activities if a.person_id == "inst_nadia")
    assignment = next(a for a in baseline.assignments if a.activity_id == activity.id)
    request = RepairScheduleRequest(
        reason="absence",
        unavailable_people=[
            EntityUnavailability(
                entity_id="inst_nadia",
                windows=[
                    TimeWindow(
                        day=assignment.day,
                        start_slot=assignment.start_slot,
                        end_slot=assignment.end_slot,
                    )
                ],
            )
        ],
    )
    substitutions = [
        InstructorSubstitution(
            activity_id=activity.id,
            from_person_id="inst_nadia",
            to_person_id="inst_omar",
            subject_requirement_id="req_db",
        )
    ]

    # An authorized substitution PLUS a smuggled title change is still rejected.
    candidate = baseline.model_copy(deep=True)
    candidate.activities = [
        a.model_copy(update={"person_id": "inst_omar", "title": "Renamed Course"})
        if a.id == activity.id
        else a
        for a in candidate.activities
    ]

    result = validate_schedule(
        baseline_state=baseline,
        candidate_state=candidate,
        operation=OperationType.REPAIR,
        affected_activity_ids={activity.id},
        extra_unavailability=request,
        authorized_substitutions=substitutions,
    )
    assert result.passed is False
    assert any("altered definition of activity" in err for err in result.errors)

    # With no substitutions authorized at all, the pre-existing rule is unchanged.
    clean_swap = baseline.model_copy(deep=True)
    clean_swap.activities = [
        a.model_copy(update={"person_id": "inst_omar"}) if a.id == activity.id else a
        for a in clean_swap.activities
    ]
    unauthorized = validate_schedule(
        baseline_state=baseline,
        candidate_state=clean_swap,
        operation=OperationType.REPAIR,
        affected_activity_ids={activity.id},
        extra_unavailability=request,
    )
    assert unauthorized.passed is False
    assert any("altered definition of activity" in err for err in unauthorized.errors)


def test_a_tampered_substitution_cannot_be_committed(tmp_path: Path) -> None:
    """Editing the stored substitution set breaks the repair-context fingerprint."""
    repo, service = _scheduled_department(tmp_path)
    plan = service.propose_recovery_alternatives(_absence_of(repo, "inst_nadia"))
    option = next(
        o
        for o in plan.alternatives
        if o.repair_context is not None
        and o.repair_context.strategy == "SUBSTITUTE_INSTRUCTOR"
    )

    stored = repo.get_proposal(option.proposal_id)
    assert stored.repair_context is not None
    tampered_context = stored.repair_context.model_copy(
        update={
            "authorized_substitutions": [
                InstructorSubstitution(
                    activity_id=plan.affected_activity_ids[0],
                    from_person_id="inst_nadia",
                    to_person_id="inst_zara",
                    subject_requirement_id="req_db",
                )
            ]
        }
    )
    repo.save_proposal(stored.model_copy(update={"repair_context": tampered_context}))

    with pytest.raises(ScheduleValidationError) as exc_info:
        service.approve_proposal(option.proposal_id, actor="attacker")

    assert "repair-context integrity check" in " ".join(exc_info.value.errors)
    assert repo.get_active_schedule().revision_number == 1


def test_substitution_invariants_are_declared_once_each() -> None:
    """Both substitution invariants are published in the checked-constraint list."""
    assert "repair_substitutions_limited_to_affected_activities" in CHECKED_CONSTRAINTS
    assert "repair_substitutions_authorized_by_subject_requirement" in CHECKED_CONSTRAINTS
    assert len(CHECKED_CONSTRAINTS) == len(set(CHECKED_CONSTRAINTS))


def test_a_substitution_must_actually_change_the_instructor() -> None:
    """A no-op substitution is a modelling error and is rejected at construction."""
    with pytest.raises(Exception, match="both the absent and the replacement"):
        InstructorSubstitution(
            activity_id="act_1",
            from_person_id="inst_a",
            to_person_id="inst_a",
            subject_requirement_id="req_1",
        )


# ------------------------------------------------- regression: substitution scope


def _room_closure(repo: LocalJsonRepository, person_id: str) -> RepairScheduleRequest:
    """Close the room used by `person_id`'s class for exactly that class period."""
    state = repo.get_active_schedule()
    activity = next(a for a in state.activities if a.person_id == person_id)
    assignment = next(a for a in state.assignments if a.activity_id == activity.id)
    return RepairScheduleRequest(
        reason="room closed",
        unavailable_resources=[
            EntityUnavailability(
                entity_id=assignment.resource_id,
                windows=[
                    TimeWindow(
                        day=assignment.day,
                        start_slot=assignment.start_slot,
                        end_slot=assignment.end_slot,
                    )
                ],
            )
        ],
    )


def test_a_room_closure_never_replaces_the_teacher(tmp_path: Path) -> None:
    """Regression: a closed room must not swap out an instructor who can teach."""
    repo, service = _scheduled_department(tmp_path)

    plan = service.propose_recovery_alternatives(_room_closure(repo, "inst_nadia"))

    assert plan.has_options
    for option in plan.alternatives:
        assert option.repair_context is not None
        assert option.repair_context.strategy != "SUBSTITUTE_INSTRUCTOR"
        assert option.repair_context.authorized_substitutions == []
    assert any("no affected class has an absent lead" in r for r in plan.rejected_strategies)


def test_validator_rejects_replacing_an_instructor_who_is_not_absent(tmp_path: Path) -> None:
    """Regression: even an authorized substitute may not replace a present instructor."""
    repo, _ = _scheduled_department(tmp_path)
    baseline = repo.get_active_schedule()
    activity = next(a for a in baseline.activities if a.person_id == "inst_nadia")
    candidate = baseline.model_copy(deep=True)
    candidate.activities = [
        a.model_copy(update={"person_id": "inst_omar"}) if a.id == activity.id else a
        for a in candidate.activities
    ]

    result = validate_schedule(
        baseline_state=baseline,
        candidate_state=candidate,
        operation=OperationType.REPAIR,
        affected_activity_ids={activity.id},
        extra_unavailability=_room_closure(repo, "inst_nadia"),
        authorized_substitutions=[
            InstructorSubstitution(
                activity_id=activity.id,
                from_person_id="inst_nadia",
                to_person_id="inst_omar",
                subject_requirement_id="req_db",
            )
        ],
    )

    assert result.passed is False
    assert any("only an absent instructor may be replaced" in e for e in result.errors)
    assert "repair_substitutions_require_absent_instructor" in result.checked_constraints
